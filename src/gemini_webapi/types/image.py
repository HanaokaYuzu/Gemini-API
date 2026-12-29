import hashlib
import mimetypes
import re
from datetime import datetime
from pathlib import Path
from textwrap import shorten
from typing import Any

from curl_cffi import CurlFollow, CurlHttpVersion
from curl_cffi.requests import AsyncSession
from curl_cffi.requests.exceptions import HTTPError
from pydantic import BaseModel, ConfigDict
from pydantic import Field as PydanticField

from gemini_webapi.constants import BROWSER_TYPE, Headers, format_http_version
from gemini_webapi.utils import logger
from gemini_webapi.utils.urls import client_authuser, with_media_query

_IMAGE_SIZE_SUFFIX_RE = re.compile(r"=(?:s\d+-(?:rw|rj)|d-I)(?:\?.*)?$")
_CDN_POINTER_MAX_HOPS = 5


class Image(BaseModel):
    """A single image object returned from Gemini.

    Parameters
    ----------
    url: `str`
        URL of the image.
    title: `str`, optional
        Title of the image, defaults to "[Image]".
    alt: `str`, optional
        Optional description of the image.
    proxy: `str`, optional
        Proxy used when saving image.
    client: `AsyncSession`, optional
        Used for saving file with authentication if needed.

    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    url: str
    title: str = "[Image]"
    alt: str = ""
    proxy: str | None = None
    client: AsyncSession | None = None
    _default_filename_suffix: str = "image"

    def _get_url_for_hash(self) -> str:
        return self.url

    def __repr__(self) -> str:
        return (
            f"Image(title={self.title!r}, alt={shorten(self.alt, width=100)!r}, url={self.url!r})"
        )

    async def save(
        self,
        path: str = "temp",
        filename: str | None = None,
        verbose: bool = False,
        client: AsyncSession | None = None,
        **kwargs,
    ) -> str:
        """Saves the image to disk.

        Parameters
        ----------
        path: `str`, optional
            Directory path to save the image, defaults to "./temp".
        filename: `str | None`, optional
            File name to save the image. Defaults to a unique generated name.
        verbose: `bool`, optional
            If True, will print the path of the saved file or warning for invalid file name. Defaults to False.
        client: `AsyncSession | None`, optional
            Client used for requests.
        kwargs: `dict`, optional
            Additional arguments passed to the specific image's `_perform_save` implementation.
            For example, `GeneratedImage` accepts `full_size (bool)`.

        Returns
        -------
        `str`
            Absolute path of the saved image if successful.

        Raises
        ------
        `curl_cffi.requests.exceptions.HTTPError`
            If the network request failed.

        """
        if not filename or not Path(filename).suffix:
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            url_hash = hashlib.sha256(self._get_url_for_hash().encode()).hexdigest()[:10]
            base_name = Path(filename).stem if filename else self._default_filename_suffix
            filename = f"{timestamp}_{url_hash}_{base_name}"

        close_client = False
        req_client = client or self.client
        if not req_client:
            client_ref = getattr(self, "client_ref", None)
            cookies = getattr(client_ref, "cookies", None) if client_ref else None
            impersonate: Any = (
                getattr(client_ref, "impersonate", BROWSER_TYPE) if client_ref else BROWSER_TYPE
            )
            req_client = AsyncSession(
                impersonate=impersonate,
                allow_redirects=CurlFollow.SAFE,
                http_version=CurlHttpVersion.NONE,
                cookies=cookies,
                proxy=self.proxy,
            )
            close_client = True

        try:
            path_obj = Path(path)
            path_obj.mkdir(parents=True, exist_ok=True)
            return await self._perform_save(req_client, path_obj, filename, verbose, **kwargs)
        finally:
            if close_client:
                await req_client.close()

    def _store_response(
        self,
        response: Any,
        path_obj: Path,
        filename: str,
        verbose: bool,
    ) -> str:
        if response.status_code != 200:
            raise HTTPError(f"Error downloading image: {response.status_code} {response.reason}")
        path_obj_file = Path(filename)
        if not path_obj_file.suffix:
            content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
            ext = mimetypes.guess_extension(content_type) or ".png"
            filename = f"{filename}{ext}"

        dest = path_obj / filename
        dest.write_bytes(response.content)

        if verbose:
            logger.info(f"Image saved as {dest.resolve()}")

        return str(dest.resolve())

    async def _perform_save(
        self, req_client: AsyncSession, path_obj: Path, filename: str, verbose: bool
    ) -> str:
        """Base implementation: simple download."""
        response = await req_client.get(self.url, headers=Headers.REFERER.value)
        if verbose:
            logger.debug(
                f"HTTP Request: GET {self.url} [{response.status_code}] (HTTP/{format_http_version(response.http_version)})"
            )
        return self._store_response(response, path_obj, filename, verbose)


class WebImage(Image):
    """Image retrieved from web.

    Returned when asking Gemini to "SEND an image of [something]".
    """


class GeneratedImage(Image):
    """Image generated by Gemini.

    Returned when asking Gemini to "GENERATE an image of [something]".

    Parameters
    ----------
    client_ref: `GeminiClient`, optional
        Reference to the GeminiClient instance.
    cid: `str`, optional
        Chat ID.
    rid: `str`, optional
        Reply ID.
    rcid: `str`, optional
        Reply candidate ID.
    image_id: `str`, optional
        Image ID generated.

    """

    client_ref: Any = None
    cid: str = ""
    rid: str = ""
    rcid: str = ""
    image_id: str = ""
    # Generated-image metadata used to build the full-size request body.
    raw_generation_data: Any = PydanticField(default=None, exclude=True, repr=False)
    raw_generation_index: int = PydanticField(default=0, exclude=True, repr=False)

    @staticmethod
    def _is_image_response(response: Any) -> bool:
        if response.status_code != 200:
            return False
        content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type.startswith("image/") or content_type in {
            "application/octet-stream",
            "binary/octet-stream",
        }:
            return True
        if not content_type:
            pointer = (getattr(response, "text", "") or "").strip()
            return not pointer.startswith(("http://", "https://"))
        return False

    @staticmethod
    def _unexpected_response_error(response: Any) -> HTTPError:
        content_type = (
            response.headers.get("content-type", "").split(";")[0].strip().lower() or "unknown"
        )
        return HTTPError(
            "Error downloading image: expected an image response, got "
            f"{response.status_code} {response.reason} ({content_type})"
        )

    def _preview_size_suffix(self) -> str:
        try:
            dimensions = self.raw_generation_data[0][3][15]
        except (TypeError, IndexError, KeyError):
            dimensions = None
        if isinstance(dimensions, list) and dimensions:
            width = dimensions[0] if isinstance(dimensions[0], int) else 0
            height = dimensions[1] if len(dimensions) > 1 and isinstance(dimensions[1], int) else 0
            if max(width, height) >= 2048:
                return "s2048-rw"
        return "s1024-rw"

    def _cdn_url(self, base_url: str, suffix: str) -> str:
        return with_media_query(
            f"{base_url}={suffix}",
            authuser=client_authuser(self.client_ref),
            alr=True,
        )

    async def _fetch_cdn_response(
        self,
        req_client: AsyncSession,
        url: str,
        verbose: bool = False,
    ) -> Any:
        """Follow the CDN's text/plain pointers until the image binary is returned."""
        response = await req_client.get(url, headers=Headers.REFERER.value)
        if verbose:
            logger.debug(
                f"HTTP Request: GET {url} [{response.status_code}] "
                f"(HTTP/{format_http_version(response.http_version)})"
            )
        for _ in range(_CDN_POINTER_MAX_HOPS):
            if not self._is_image_response(response):
                if response.status_code != 200:
                    return response
                content_type = (
                    response.headers.get("content-type", "").split(";")[0].strip().lower()
                )
                if not content_type.startswith("text/") and content_type:
                    return response
                pointer = (response.text or "").strip()
                if not pointer.startswith(("http://", "https://")):
                    return response
                response = await req_client.get(pointer, headers=Headers.REFERER.value)
                if verbose:
                    logger.debug(
                        f"HTTP Request: GET {pointer} [{response.status_code}] "
                        f"(HTTP/{format_http_version(response.http_version)})"
                    )
                continue
            return response
        return response

    # @override
    async def _perform_save(
        self,
        req_client: AsyncSession,
        path_obj: Path,
        filename: str,
        verbose: bool,
        full_size: bool = True,
    ) -> str:
        """Internal method for saving GeneratedImage, handling full size resolution.

        Parameters
        ----------
        req_client: `AsyncSession`
             Client used for requests.
        path_obj: `Path`
            Path to save the image.
        filename: `str`
            Base filename.
        verbose: `bool`
            Prints status if True.
        full_size: `bool`, optional
            Modifies preview URLs to fetch full-size images. Defaults to True.

        Returns
        -------
        `str`
            Absolute path of the saved image if successfully saved.

        """
        base_url = _IMAGE_SIZE_SUFFIX_RE.sub("", self.url)
        if full_size:
            if all([self.client_ref, self.cid, self.rid, self.rcid, self.image_id]):
                original_url = None
                try:
                    original_url = await self.client_ref._get_full_size_image(
                        cid=self.cid,
                        rid=self.rid,
                        rcid=self.rcid,
                        image_id=self.image_id,
                        image_data=self.raw_generation_data,
                        image_index=self.raw_generation_index,
                    )
                except Exception as e:
                    logger.debug(
                        f"Failed to fetch full size image URL via RPC: {e}, falling back to default URL suffix."
                    )
                if original_url:
                    req_url = self._cdn_url(original_url, "d-I")
                    try:
                        response = await self._fetch_cdn_response(
                            req_client, req_url, verbose=verbose
                        )
                    except Exception as e:
                        logger.debug(
                            f"Failed to fetch full size image from CDN: {e}, falling back to default URL suffix."
                        )
                    else:
                        if self._is_image_response(response):
                            return self._store_response(response, path_obj, filename, verbose)
                        logger.debug(
                            "Full size image request returned "
                            f"{response.status_code} {response.reason}, falling back to default URL suffix."
                        )

            fallback_url = self._cdn_url(base_url, "s2048-rw")
            try:
                response = await self._fetch_cdn_response(req_client, fallback_url, verbose=verbose)
            except Exception as e:
                logger.debug(f"Failed to fetch sized image URL: {e}")
                raise
            if self._is_image_response(response):
                return self._store_response(response, path_obj, filename, verbose)
            logger.debug(
                "Sized image request returned "
                f"{response.status_code} {response.reason}; no legacy fallback is used."
            )
            raise self._unexpected_response_error(response)

        preview_url = self._cdn_url(base_url, self._preview_size_suffix())
        try:
            response = await self._fetch_cdn_response(req_client, preview_url, verbose=verbose)
        except Exception as e:
            logger.debug(f"Failed to fetch preview image URL: {e}")
            raise
        if self._is_image_response(response):
            return self._store_response(response, path_obj, filename, verbose)
        logger.debug(
            "Preview image request returned "
            f"{response.status_code} {response.reason}; no legacy fallback is used."
        )
        raise self._unexpected_response_error(response)

    async def edit(self, prompt: str, **kwargs) -> Any:
        """Edit this generated image in the conversation."""
        if self.client_ref is None:
            raise ValueError("This generated image is not attached to a GeminiClient.")
        return await self.client_ref.edit_image(prompt, self, **kwargs)


class GeneratedGif(GeneratedImage):
    """Animated GIF generated by Gemini's image/GIF tools."""

    title: str = "[Generated GIF]"
    _default_filename_suffix: str = "gif"

    # @override
    async def _perform_save(
        self,
        req_client: AsyncSession,
        path_obj: Path,
        filename: str,
        verbose: bool,
        full_size: bool = True,
    ) -> str:
        """Download the animated image without image-CDN size suffixing."""
        url = with_media_query(self.url, authuser=client_authuser(self.client_ref))
        response = await req_client.get(url, headers=Headers.REFERER.value)
        if verbose:
            logger.debug(
                f"HTTP Request: GET {url} [{response.status_code}] "
                f"(HTTP/{format_http_version(response.http_version)})"
            )
        return self._store_response(response, path_obj, filename, verbose)
