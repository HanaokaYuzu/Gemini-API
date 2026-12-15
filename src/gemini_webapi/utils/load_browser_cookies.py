import importlib.util
from concurrent.futures import ThreadPoolExecutor
from http.cookiejar import CookieJar

from .logger import logger

# `browser-cookie3` ships with the optional `browser` extra, imported lazily below
HAS_BC3 = importlib.util.find_spec("browser_cookie3") is not None


def load_browser_cookies(domain_name: str = "", verbose: bool = False) -> dict:
    """Try to load cookies from all supported browsers and return combined cookiejar.
    Optionally pass in a domain name to only load cookies from the specified domain.

    Parameters
    ----------
    domain_name : str, optional
        Domain name to filter cookies by, by default will load all cookies without filtering.
    verbose : bool, optional
        If `True`, will print more infomation in logs.

    Returns
    -------
    `dict[str, list[dict]]`
        Dictionary with browser as keys and their cookies for the specified domain as values.
        Each cookie is a dictionary: `{"name": str, "value": str, "domain": str, "path": str, "expires": int}`.
        Only browsers that have cookies for the specified domain will be included.

    """
    try:
        import browser_cookie3 as bc3
    except ImportError:
        if verbose:
            logger.debug(
                "Optional dependency 'browser-cookie3' not found. Skipping browser cookie loading."
            )
        return {}

    # Firefox/LibreWolf and Safari cookies are not bound to Chrome's Device
    # Bound Session Credentials (DBSC) and can still be rotated through
    # RotateCookies; try them before Chromium-based profiles.
    browser_fns = [
        bc3.firefox,
        bc3.librewolf,
        bc3.safari,
        bc3.chrome,
        bc3.chromium,
        bc3.brave,
        bc3.edge,
        bc3.opera,
        bc3.opera_gx,
        bc3.vivaldi,
    ]

    cookies = {}

    def fetch_cookies(cookie_fn):
        try:
            jar: CookieJar = cookie_fn(domain_name=domain_name)
            if jar:
                cookie_list = []
                for cookie in jar:
                    if not cookie.is_expired():
                        cookie_list.append(
                            {
                                "name": cookie.name,
                                "value": cookie.value,
                                "domain": cookie.domain,
                                "path": cookie.path,
                                "expires": cookie.expires,
                            }
                        )
                if cookie_list:
                    return cookie_fn.__name__, cookie_list
        except bc3.BrowserCookieError:
            pass
        except PermissionError:
            if verbose:
                logger.warning(
                    f"Permission denied while trying to load cookies from {cookie_fn.__name__}."
                )
        except Exception:
            if verbose:
                logger.debug(
                    f"Failed to load cookies from {cookie_fn.__name__} (may not be installed)."
                )
        return None

    with ThreadPoolExecutor(max_workers=len(browser_fns)) as executor:
        futures = [executor.submit(fetch_cookies, fn) for fn in browser_fns]
        # Collect in the priority order above instead of completion order so
        # Firefox cookies are selected first when several browsers have a session.
        for future in futures:
            result = future.result()
            if result:
                browser_name, cookie_dict = result
                cookies[browser_name] = cookie_dict

    return cookies
