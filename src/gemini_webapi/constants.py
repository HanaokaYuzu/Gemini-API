import re
from enum import Enum, IntEnum, StrEnum

from curl_cffi import CurlHttpVersion
from curl_cffi.requests import BrowserTypeLiteral


class Field(IntEnum):
    """Identifiers for rich-content sections in Gemini responses.

    Response containers may store sections positionally or in sparse bundles.
    ``utils.get_field`` resolves either representation by identifier so reads
    do not depend on raw container offsets.

    Identifiers are scoped per container. These identify sections of a
    candidate's rich-content block; ``CITATIONS`` also appears in research
    document source containers.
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
ATTACHMENT_IMAGE_TAG_RE = re.compile(
    r"""<Image\b(?=(?:[^>"']|"[^"]*"|'[^']*')*\bsrc=["']image_generation_content/)"""
    r"""(?:[^>"']|"[^"]*"|'[^']*')*?/>\n*"""
)
ATTACHMENT_IMAGE_TAG_PARTIAL_RE = re.compile(
    r"""<Image\b(?=(?:[^>"']|"[^"]*"|'[^']*')*\bsrc=["']image_generation_content/)"""
    r"""(?:[^>"']|"[^"]*"|'[^']*')*$"""
)
GENERATED_GIF_RE = re.compile(r"https?://googleusercontent\.com/generated_animated_image/[0-9]+")
GENERATED_IMAGE_ID_RE = re.compile(
    r"https?://googleusercontent\.com/image_generation_content/[0-9]+(?:_[0-9]+)?"
)
MODEL_PREFIX_RE = re.compile(r"^gemini-(?:[0-9]+(?:\.[0-9]+)?-)?")
DEFAULT_METADATA = ["", "", "", None, None, None, None, None, None, ""]

DEFAULT_LANGUAGE = "en"
DEFAULT_PUSH_ID = "feeds/mcudyrk2a4khkz"
GEMINI_ORIGIN = "https://gemini.google.com"
NOTEBOOK_URL_PREFIX = f"{GEMINI_ORIGIN}/notebook"
GOOGLE_DOCS_URL_PREFIX = "https://docs.google.com/document/d"
AUTHUSER_HEADER = "X-Goog-AuthUser"

COOKIE_CACHE_PREFIX = ".cached_cookies_"
COOKIE_CACHE_EXTENSION = ".json"
BROWSER_COOKIE_CACHE_KEY = "browser_cookie3"
COOKIE_1PSID = "__Secure-1PSID"
COOKIE_1PSIDTS = "__Secure-1PSIDTS"


class Endpoint(StrEnum):
    GOOGLE = "https://www.google.com"
    INIT = "https://gemini.google.com/app"
    ROTATE_COOKIES = "https://accounts.google.com/RotateCookies"
    ROTATE_COOKIES_PAGE = "https://accounts.google.com/RotateCookiesPage"
    UPLOAD = "https://push.clients6.google.com/upload/"
    SKILL_UPLOAD = "https://contribution.usercontent.google.com/upload"
    BATCH_EXEC = "https://gemini.google.com/_/BardChatUi/data/batchexecute"
    DRIVE_UPLOAD = "https://clients6.google.com/upload/drive/v3/files"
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

    # Notebook methods
    LIST_NOTEBOOKS = "CNgdBe"
    GET_NOTEBOOK = "HcT8bb"
    CREATE_NOTEBOOK = "oMH3Zd"
    UPDATE_NOTEBOOK = "kHv0Vd"
    DELETE_NOTEBOOK = "Nwkn9"
    ADD_NOTEBOOK_SOURCE = "N85E0b"

    # Skills methods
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
    # Tasks / Remy goal & onboarding methods
    GET_REMY_GOAL = "mXV10b"
    LIST_GOALS = "I4z33b"
    GET_GOAL_DETAILS = "C3Ol1d"
    LIST_REMY_GOALS = "GS7W1"
    SEARCH_REMY_GOALS = "cf1Ioc"
    DELETE_REMY_GOAL = "w4yNDb"
    UPDATE_REMY_GOAL = "Dxg8ke"
    DELETE_GOAL = "RhRiac"
    UPDATE_GOAL = "j3YIue"
    CREATE_REMY_SCHEDULE = "mDJkAd"
    LIST_REMY_SCHEDULES = "Ey90Ac"
    LIST_RECOMMENDED_REMY_SCHEDULES = "q2vb0"
    READ_REMY_SCHEDULE = "Mfr55e"
    UPDATE_REMY_SCHEDULE = "xrJXie"
    DELETE_REMY_SCHEDULE = "CK9lTc"
    MARK_TASKS_AS_READ = "k81mDb"
    PAUSE_TASK = "DH63Df"
    RESUME_TASK = "uFEB7"
    UPDATE_TASK = "HRoTod"
    GET_PENDING_ONBOARDING_STEPS = "UQJUK"
    ACCEPT_TERMS_OF_SERVICE = "UVb0T"
    GET_TERMS_OF_SERVICE_VERSION = "F6qrid"
    LIST_REGISTERED_DEVICES = "jhFLFf"
    LIST_PERMISSIONS = "eCfoKd"
    WEB_REPORT_CLIENT_PRESENCE = "Z6Hbd"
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
    EDIT_GENERATED_IMAGE = "D3d6bb"
    GET_ABUSE_STATUS = "GPRiHf"
    UPDATE_USER_PREFERENCES = "L5adhe"
    READ_USER_PREFERENCES = "ESY5D"
    CONTINUE_SHARED_CONVERSATION = "ra9Swb"


# Header sets are built here rather than inline in `Headers` so that every enum
# member is a plain reference, keeping them recognizable as members to linters
_REFERER_ONLY_HEADERS = {
    "Referer": f"{GEMINI_ORIGIN}/",
}
_REFERER_HEADERS = {
    "Origin": GEMINI_ORIGIN,
    **_REFERER_ONLY_HEADERS,
}
_SAME_DOMAIN_HEADERS = {
    "X-Same-Domain": "1",
}
_GEMINI_HEADERS = {
    "Content-Type": "application/x-www-form-urlencoded;charset=utf-8",
    **_REFERER_HEADERS,
}
_USAGE_HEADERS = {
    "Accept": "application/json",
    "Sec-Fetch-Mode": "cors",
    **_REFERER_ONLY_HEADERS,
}
_ROTATE_COOKIES_PAGE_HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/jxl,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
    **_REFERER_ONLY_HEADERS,
    "Sec-Fetch-Dest": "iframe",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "same-site",
    "Upgrade-Insecure-Requests": "1",
}
_ROTATE_COOKIES_HEADERS = {
    "Accept": "*/*",
    "Cache-Control": "no-cache",
    "Content-Type": "application/json",
    "Origin": "https://accounts.google.com",
    "Pragma": "no-cache",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "same-origin",
    "Sec-Fetch-Site": "same-origin",
}
_UPLOAD_HEADERS = {"X-Tenant-Id": "bard-storage"}
_DRIVE_UPLOAD_HEADERS = {
    **_REFERER_HEADERS,
    "Accept": "*/*",
    "X-Requested-With": "XMLHttpRequest",
}


class Headers(Enum):
    REFERER = _REFERER_HEADERS
    REFERER_ONLY = _REFERER_ONLY_HEADERS
    SAME_DOMAIN = _SAME_DOMAIN_HEADERS
    GEMINI = _GEMINI_HEADERS
    USAGE = _USAGE_HEADERS
    ROTATE_COOKIES_PAGE = _ROTATE_COOKIES_PAGE_HEADERS
    ROTATE_COOKIES = _ROTATE_COOKIES_HEADERS
    UPLOAD = _UPLOAD_HEADERS
    DRIVE_UPLOAD = _DRIVE_UPLOAD_HEADERS


class AccountStatus(IntEnum):
    """Numeric status codes returned by the GetUserStatus RPC and their descriptions."""

    description: str  # Second element of each member value, assigned in __new__

    AVAILABLE = 1000, "Account is authorized and has normal access."

    ACCESS_TEMPORARILY_UNAVAILABLE = (
        1014,
        "Account status could not be retrieved due to a temporary session or server issue.",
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
    """Known error codes returned from server, matching the live web error map."""

    CANCELLED = 1001
    UNKNOWN = 1002
    INVALID_ARGUMENT = 1003
    DEADLINE_EXCEEDED = 1004
    NOT_FOUND = 1005
    ALREADY_EXISTS = 1006
    PERMISSION_DENIED = 1007
    RESOURCE_EXHAUSTED = 1008
    FAILED_PRECONDITION = 1009
    ABORTED = 1010
    OUT_OF_RANGE = 1011
    UNIMPLEMENTED = 1012
    INTERNAL = 1013
    UNAVAILABLE = 1014
    DATA_LOSS = 1015
    UNAUTHENTICATED = 1016
    USER_OUT_OF_AGENT_MODE_QUOTA = 1023
    USER_OUT_OF_GENERATION_QUOTA = 1030
    USER_OUT_OF_STORAGE_QUOTA = 1031
    USER_OUT_OF_DRIVE_QUOTA = 1032
    NOT_AVAILABLE_UNTRUSTED = 1033
    NOT_AVAILABLE_FOR_SUPERVISED_ACCOUNT = 1034
    NOT_AVAILABLE_FOR_MINOR = 1035
    USER_OUT_OF_FILE_UPLOAD_GENERATION_QUOTA = 1036
    USER_OUT_OF_THINKING_PROMPT_QUOTA = 1037
    TOS_NOT_ACCEPTED = 1040
    REQUIRES_ACTIVITY_ON = 1041
    REQUIRES_ADVANCED = 1042
    REQUIRES_ACTIVITY_OFF = 1043
    REQUIRES_DMA52 = 1044
    MISMATCHED_BARD_MODE = 1050
    MODEL_HEADER_INVALID = 1052  # Handled numerically by live web; no string name in its map
    USER_OUT_OF_VIDEO_GENERATION_QUOTA = 1053
    NOT_AVAILABLE_FOR_SUPERVISED_ACCOUNT_GUARDIAN_PERMISSION_REVOKED = 1054
    USER_OUT_OF_STRUCTURED_THINKING_PROMPT_QUOTA = 1055
    USER_OUT_OF_IMAGE_GENERATION_QUOTA = 1056
    NOT_AVAILABLE_FOR_SUPERVISED_ACCOUNT_GUARDIAN_APPROVAL_REQUIRED = 1057
    NOT_AVAILABLE_IN_LOCATION = 1060
    NOT_AVAILABLE_FOR_ACCOUNT = 1061
    NOT_AVAILABLE_FOR_DASHER = 1062
    NOT_AVAILABLE_FOR_DASHER_SAA_OFF = 1063
    NOT_AVAILABLE_FOR_DASHER_ENTERPRISE = 1064
    NOT_AVAILABLE_FOR_HIPAA_USER = 1065
    USER_OUT_OF_UI_GENERATION_QUOTA = 1068
    USER_OUT_OF_FAST_DYNAMIC_THINKING_PROMPT_QUOTA = 1069
    NOT_AVAILABLE_FOR_DASHER_CAA = 1070
    USER_OUT_OF_CONVERSATION_IMPORT_QUOTA = 1071
    USER_OUT_OF_ROBIN_AUTOMATION_QUOTA = 1075
    AGENCY_INTERNAL_CHANNEL_ERROR = 1076
    USER_OUT_OF_QUERIES_QUOTA = 1087
    OVERLOADED_TOO_MANY_RETRIES = 1088
    NO_SPEECH_RECOGNITION_RESULT = 1090
    USER_OUT_OF_DEVICE_ASSISTANCE_QUOTA = 1093
    USER_OUT_OF_LIVE_TRANSLATION_QUOTA = 1094
    BAS_THROTTLE_OVER_LIMIT = 1095
    FOOTPRINTS_SERVICE_INTERNAL = 1096
    REQUESTED_PARENT_ID_NOT_IN_HISTORY = 1097
    ALS_SERVICE_INTERNAL = 1099
    CONTRIBUTION_SERVICE_INTERNAL = 1100
    AGENCY_PROTOCOL_ERROR = 1122
    TPU_OVERLOAD = 1155
    INVALID_REQUEST_ID = 1156
    INVALID_RESPONSE_ID = 1157
    BARD_FE_THROTTLE_OVER_LIMIT = 1159
    USER_OUT_OF_REAL_TIME_AMBIENT_TRANSLATION_QUOTA = 1161
    BARD_TOOL_SERVICE_INTERNAL = 1162
    REMY_TEMPORARILY_DISABLED = 1171
    USER_OUT_OF_REMY_QUOTA = 1173
    AGENCY_SESSION_EXPIRED = 1174
    RECONNECT_SESSION_UNKNOWN = 1181
    AGENCY_CONNECTION_FAILED = 1185
    GEMINI_QUOTA_SERVICE_INTERNAL = 1186
    RECONNECT_TURN_ALREADY_EXISTS = 1196
    UNMAPPED_PIVOT_REASON_ERROR = 1207
    PLANNER_FAILED_TO_HANDLE_SUB_AGENT_ERROR = 1208
    PLANNER_EXECUTION_ERROR = 1209
    BEYOND_GENERATE_CONTENT_ERROR = 1211
    NOT_AVAILABLE_FOR_SUPERVISED_ACCOUNT_DAILY_LIMIT_REACHED = 1214
    BROWSER_CONTEXT_PAGE_CONTENT_TOO_DEEP = 1221
    BLUEDOG_TURN_ALREADY_COMPLETED = 1281
    REMY_BROWSER_AGENT_FAILED = 1285


# Quota failures all use the same user-facing recovery path:
# the server returns a BardErrorInfo with a code and (usually) a next-reset
# timestamp, and the frontend shows the daily-limit / quota dialog with the
# reset time. Keep every quota code here so new ones are classified correctly.
QUOTA_ERROR_CODES = frozenset(
    {
        ErrorCode.USER_OUT_OF_AGENT_MODE_QUOTA,
        ErrorCode.USER_OUT_OF_GENERATION_QUOTA,
        ErrorCode.USER_OUT_OF_STORAGE_QUOTA,
        ErrorCode.USER_OUT_OF_DRIVE_QUOTA,
        ErrorCode.USER_OUT_OF_FILE_UPLOAD_GENERATION_QUOTA,
        ErrorCode.USER_OUT_OF_THINKING_PROMPT_QUOTA,
        ErrorCode.USER_OUT_OF_VIDEO_GENERATION_QUOTA,
        ErrorCode.USER_OUT_OF_STRUCTURED_THINKING_PROMPT_QUOTA,
        ErrorCode.USER_OUT_OF_IMAGE_GENERATION_QUOTA,
        ErrorCode.USER_OUT_OF_UI_GENERATION_QUOTA,
        ErrorCode.USER_OUT_OF_FAST_DYNAMIC_THINKING_PROMPT_QUOTA,
        ErrorCode.USER_OUT_OF_CONVERSATION_IMPORT_QUOTA,
        ErrorCode.USER_OUT_OF_ROBIN_AUTOMATION_QUOTA,
        ErrorCode.USER_OUT_OF_QUERIES_QUOTA,
        ErrorCode.USER_OUT_OF_DEVICE_ASSISTANCE_QUOTA,
        ErrorCode.USER_OUT_OF_LIVE_TRANSLATION_QUOTA,
        ErrorCode.USER_OUT_OF_REAL_TIME_AMBIENT_TRANSLATION_QUOTA,
        ErrorCode.USER_OUT_OF_REMY_QUOTA,
        ErrorCode.NOT_AVAILABLE_FOR_SUPERVISED_ACCOUNT_DAILY_LIMIT_REACHED,
    }
)


def format_http_version(version_int: int) -> str:
    """Format the raw HTTP version integer from curl_cffi into a human-readable string."""
    try:
        return CurlHttpVersion(version_int).name
    except ValueError:
        return str(version_int)
