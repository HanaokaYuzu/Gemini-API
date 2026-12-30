import io
import mimetypes
import random
from pathlib import Path

from curl_cffi import CurlMime
from curl_cffi.requests import AsyncSession
from pydantic import ConfigDict, validate_call

from gemini_webapi.constants import Endpoint, Headers, format_http_version
from gemini_webapi.exceptions import APIError

from .logger import logger
from .urls import with_authuser_query


def _generate_random_name(extension: str = ".txt") -> str:
    """Generate a random filename using a large integer for better performance."""
    return f"input_{random.randint(1000000, 9999999)}{extension}"


def _sniff_extension(content: bytes) -> str:
    """Choose an extension for in-memory uploads from common magic bytes."""
    if content.startswith(b"%PDF-"):
        return ".pdf"
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if content.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if content.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    if content[:4] == b"RIFF":
        if content[8:12] == b"WEBP":
            return ".webp"
        if content[8:12] == b"WAVE":
            return ".wav"
        if content[8:12] == b"AVI ":
            return ".avi"
    if content.startswith(b"OggS"):
        return ".ogg"
    if content.startswith(b"fLaC"):
        return ".flac"
    if content.startswith(b"ID3"):
        return ".mp3"
    if len(content) >= 2 and content[0] == 0xFF and (content[1] & 0xE0) == 0xE0:
        return ".mp3"
    if len(content) >= 12 and content[4:8] == b"ftyp":
        return ".mp4"
    if content.startswith(b"\x1a\x45\xdf\xa3"):
        return ".webm"
    return ".txt"


def _sanitize_filename(filename: str) -> str:
    """Reduce a filename to a safe multipart basename without control characters."""
    name = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if (
        not name
        or name in {".", ".."}
        or any(ord(char) < 32 or ord(char) == 127 for char in name)
        or '"' in name
    ):
        raise ValueError("Invalid upload filename.")
    return name


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
async def upload_file(
    file: str | Path | bytes | io.BytesIO,
    client: AsyncSession,
    push_id: str,
    filename: str | None = None,
    verbose: bool = False,
    client_pctx: str | None = None,
    upload_base_url: str | None = None,
    authuser: int = 0,
) -> str:
    """Upload a file to Google's server and return its identifier.

    Parameters
    ----------
    file : `str` | `Path` | `bytes` | `io.BytesIO`
        Path to the file or file content to be uploaded.
    client: `curl_cffi.requests.AsyncSession`
        Shared async session to use for upload.
    push_id: `str`
        Push-ID header.
    filename: `str`, optional
        Name of the file to be uploaded. Auto-generated from content when omitted.
    verbose: `bool`, optional
        If `True`, will print more infomation in logs.
    client_pctx: `str`, optional
        Value for the X-Client-Pctx header.
    upload_base_url: `str`, optional
        Upload base URL from the init page, defaulting to the web client fallback.
    authuser: `int`, optional
        Signed-in Google account slot (the ``/u/N`` index); defaults to the default account.

    Returns
    -------
    `str`
        Identifier of the uploaded file.
        E.g. "/contrib_service/ttl_1d/1709764705i7wdlyx3mdzndme3a767pluckv4flj"

    Raises
    ------
    `gemini_webapi.APIError`
        If the upload request failed with a non-success status.

    """
    if isinstance(file, (str, Path)):
        file_path = Path(file)
        if not file_path.is_file():
            raise ValueError(f"{file_path} is not a valid file.")
        if not filename:
            filename = file_path.name
        file_content = file_path.read_bytes()
    elif isinstance(file, io.BytesIO):
        file_content = file.getvalue()
        if not filename:
            filename = _generate_random_name(_sniff_extension(file_content))
    elif isinstance(file, bytes):
        file_content = file
        if not filename:
            filename = _generate_random_name(_sniff_extension(file_content))
    else:
        raise ValueError(f"Unsupported file type: {type(file)}")

    filename = _sanitize_filename(filename)
    content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"

    mime_part = CurlMime()
    mime_part.addpart(
        name="file",
        content_type=content_type,
        filename=filename,
        data=file_content,
    )

    try:
        upload_url = with_authuser_query(upload_base_url or Endpoint.UPLOAD, authuser)
        request_headers = {
            **Headers.REFERER.value,
            **Headers.UPLOAD.value,
            "Push-ID": push_id,
        }
        if client_pctx:
            request_headers["X-Client-Pctx"] = client_pctx

        response = await client.post(
            url=upload_url,
            headers=request_headers,
            multipart=mime_part,
            allow_redirects=True,
        )
        if verbose:
            logger.debug(
                f"HTTP Request: POST {upload_url} [{response.status_code}] (HTTP/{format_http_version(response.http_version)})"
            )
        if response.status_code != 200:
            raise APIError(
                f"File upload failed with status {response.status_code}",
                status_code=response.status_code,
                response=response,
            )
        return response.text
    finally:
        mime_part.close()


def parse_file_name(file: str | Path | bytes | io.BytesIO) -> str:
    """Parse the file name from the given path or generate a random one for in-memory data.

    Parameters
    ----------
    file : `str` | `Path` | `bytes` | `io.BytesIO`
        Path to the file or file content.

    Returns
    -------
    `str`
        File name with extension.

    """
    if isinstance(file, (str, Path)):
        file = Path(file)
        if not file.is_file():
            raise ValueError(f"{file} is not a valid file.")
        return file.name
    if isinstance(file, io.BytesIO):
        content = file.getvalue()
    elif isinstance(file, bytes):
        content = file
    else:
        content = b""
    return _generate_random_name(_sniff_extension(content))
