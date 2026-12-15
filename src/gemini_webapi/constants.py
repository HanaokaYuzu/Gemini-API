import re
from enum import Enum, IntEnum, StrEnum

from curl_cffi import CurlHttpVersion
from curl_cffi.requests import BrowserTypeLiteral


class Field(IntEnum):
    """Field numbers inside Gemini's JSPB arrays.

    A JSPB array addresses each field by position and collects sparse high-numbered fields
    into a dict in its final slot, keyed by the field number + 1 - so field 86 appears
    either at index 86 or under key "87". `utils.get_field` resolves both, so every read
    goes through it by number rather than quoting a bundle key.

    Numbering is per container. These are the fields of a candidate's rich content block
    `[12]`, except `CITATIONS`, which carries citation groups in every container that has
    them: a grounded reply's rich content block, and `[17][1]` / `[5]` of a research
    document.
    """

    WEB_IMAGES = 1
    PROGRESS = 6
    GENERATED_IMAGES = 7
    CITATIONS = 43
    RESEARCH_PLAN = 55
    RESEARCH_PLAN_ALT = 56
    VIDEO = 59
    RESEARCH_PLAN_STATE = 69
    MEDIA = 86


BROWSER_TYPE: BrowserTypeLiteral = "chrome"  # Although Chrome is the default, we need to use Firefox to obtain the cookies to prevent DBSC issues.

CARD_CONTENT_RE = re.compile(r"^https?://googleusercontent\.com/card_content/[0-9]+")
# Placeholder links Gemini leaves in reply text where a rendered attachment belongs. The
# path can carry several segments - a web image search returns
# `image_collection/image_retrieval/<id>` - which a single-segment pattern left behind.
ARTIFACTS_RE = re.compile(
    r"https?://googleusercontent\.com/(?:[A-Za-z0-9_-]+/)+[0-9]+(?:_[0-9]+)*\n*"
)
GENERATED_GIF_RE = re.compile(r"https?://googleusercontent\.com/generated_animated_image/[0-9]+")
MODEL_PREFIX_RE = re.compile(r"^gemini-(?:[0-9]+(?:\.[0-9]+)?-)?")
DEFAULT_METADATA = ["", "", "", None, None, None, None, None, None, ""]

DEFAULT_LANGUAGE = "en"
DEFAULT_PUSH_ID = "feeds/mcudyrk2a4khkz"

COOKIE_CACHE_PREFIX = ".cached_cookies_"
COOKIE_CACHE_EXTENSION = ".json"
BROWSER_COOKIE_CACHE_KEY = "browser_cookie3"
COOKIE_1PSID = "__Secure-1PSID"
COOKIE_1PSIDTS = "__Secure-1PSIDTS"


class Endpoint(StrEnum):
    GOOGLE = "https://www.google.com"
    INIT = "https://gemini.google.com/app"
    ROTATE_COOKIES = "https://accounts.google.com/RotateCookies"
    UPLOAD = "https://content-push.googleapis.com/upload"
    SKILL_UPLOAD = "https://contribution.usercontent.google.com/upload?upload_schema=agent_skills"
    BATCH_EXEC = "https://gemini.google.com/_/BardChatUi/data/batchexecute"
    USAGE_PAGE = "https://gemini.google.com/usage"
    GRAPHQL_USAGE = (
        "https://gemini.google.com/_/BardChatUi/graphql/schemas/GEMINI_WEB_GRAPHQL/executeQuery"
    )


class GRPC(StrEnum):
    """Google RPC ids used in Gemini API."""

    # Conversation methods
    LIST_CONVERSATIONS = "MaZiqc"
    LIST_CONVERSATION_TURNS = "hNvQHb"
    GET_CONVERSATION_TURN = "EqPOKe"
    DELETE_CONVERSATION = "GzXR5e"
    UPDATE_CONVERSATION = "MUAZcd"
    MARK_LAST_CONVERSATION_TURN = "kOWVAe"
    GENERATE_HEADLINE = "ukz1Fe"

    # Skills methods (the live replacement for deprecated Gems)
    LIST_MANAGED_SKILLS = "cCSu7"
    LIST_RECOMMENDED_SKILLS = "z11P6b"
    ADD_RECOMMENDED_SKILL = "fqaGEc"
    CREATE_OR_UPDATE_SKILL = "SMuXte"
    DELETE_MANAGED_SKILL = "SL49ud"

    # Task & Research methods
    CREATE_TASK = "Jba3ib"
    GET_TASK = "kwDCne"
    GET_ALL_TASKS = "XPSWpd"
    GET_TASKS_IN_CONVERSATION = "qWymEb"
    GET_CANDIDATES = "PCck7e"
    LIST_DISCOVERY_CARDS = "ku4Jyf"
    GET_DISCOVERY_CARD = "oApPWc"
    LIST_DISCOVERY_BANNERS = "Te6DCf"

    # Artifact methods
    LIST_GEMINI_APP_ARTIFACTS = "jGArJ"
    DELETE_GEMINI_APP_ARTIFACTS = "PGX16d"

    # Memory methods
    LIST_MEMORIES = "ZKcapf"
    CREATE_MEMORY = "xVRQX"
    UPDATE_MEMORY = "gSnMcd"
    DELETE_MEMORY = "Ok9j9b"
    DELETE_ALL_MEMORIES = "YgU2Cc"

    # User & System methods
    GET_USER_STATUS = "otAQ7b"
    CHECK_QUOTA = "aPya6c"
    DOWNLOAD_GENERATED_IMAGE = "c8o8Fe"
    GET_ABUSE_STATUS = "GPRiHf"
    UPDATE_USER_PREFERENCES = "L5adhe"
    READ_USER_PREFERENCES = "ESY5D"
    CONTINUE_SHARED_CONVERSATION = "ra9Swb"


# Header sets are built here rather than inline in `Headers` so that every enum
# member is a plain reference, keeping them recognizable as members to linters
_REFERER_HEADERS = {
    "Origin": "https://gemini.google.com",
    "Referer": "https://gemini.google.com/",
}
_SAME_DOMAIN_HEADERS = {
    "X-Same-Domain": "1",
}
_GEMINI_HEADERS = {
    "Content-Type": "application/x-www-form-urlencoded;charset=utf-8",
    **_REFERER_HEADERS,
}
_ROTATE_COOKIES_HEADERS = {
    "Content-Type": "application/json",
    "Origin": "https://accounts.google.com",
}
_UPLOAD_HEADERS = {"X-Tenant-Id": "bard-storage"}


class Headers(Enum):
    REFERER = _REFERER_HEADERS
    SAME_DOMAIN = _SAME_DOMAIN_HEADERS
    GEMINI = _GEMINI_HEADERS
    ROTATE_COOKIES = _ROTATE_COOKIES_HEADERS
    UPLOAD = _UPLOAD_HEADERS


class AccountStatus(IntEnum):
    """Numeric status codes returned by the GetUserStatus RPC and their descriptions."""

    description: str  # Second element of each member value, assigned in __new__

    AVAILABLE = 1000, "Account is authorized and has normal access."

    ACCESS_TEMPORARILY_UNAVAILABLE = (
        1014,
        "Access is restricted, possibly due to regional or temporary session issues.",
    )

    UNAUTHENTICATED = (
        1016,
        "Session is not authenticated or cookies have expired. Please check your cookies.",
    )

    ACCOUNT_REJECTED = (
        1021,
        "Account access is rejected. Please check your Google Account settings.",
    )

    ACCOUNT_UNTRUSTED = (
        1033,
        "Account did not pass safety or trust checks for some features.",
    )

    TOS_PENDING = (
        1040,
        "You need to accept the latest Terms of Service to continue.",
    )

    TOS_OUT_OF_DATE = (
        1042,
        "Terms of Service are out of date; please accept the new ones.",
    )

    ACCOUNT_REJECTED_BY_GUARDIAN = (
        1054,
        "Access is blocked by a parent or guardian.",
    )

    GUARDIAN_APPROVAL_REQUIRED = (
        1057,
        "Access requires parent or guardian approval.",
    )

    LOCATION_REJECTED = (
        1060,
        "Gemini is not currently supported in your country/region.",
    )

    def __new__(cls, value: int, description: str):
        obj = int.__new__(cls, value)
        obj._value_ = value
        obj.description = description
        return obj

    @classmethod
    def from_status_code(cls, status_code: int | None) -> "AccountStatus":
        """Map numeric account status codes to AccountStatus enum members.

        Parameters
        ----------
        status_code: `int`, optional
            Numeric status code from the GetUserStatus RPC response.

        Returns
        -------
        `AccountStatus`
             The mapped AccountStatus enum member.

        """
        if status_code is None or status_code == 1000:
            return cls.AVAILABLE

        try:
            return cls(status_code)
        except ValueError:
            return cls.ACCOUNT_REJECTED


class ErrorCode(IntEnum):
    """Known error codes returned from server."""

    TEMPORARY_ERROR_1013 = (
        1013  # Randomly raised when generating with certain models, but disappears soon after
    )
    USAGE_LIMIT_EXCEEDED = 1037
    MODEL_INCONSISTENT = 1050
    MODEL_HEADER_INVALID = 1052
    IP_TEMPORARILY_BLOCKED = 1060


def format_http_version(version_int: int) -> str:
    """Format the raw HTTP version integer from curl_cffi into a human-readable string."""
    try:
        return CurlHttpVersion(version_int).name
    except ValueError:
        return str(version_int)
