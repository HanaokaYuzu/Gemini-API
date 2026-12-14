"""JSON helpers on the standard library ``json`` module.

``dumps`` keeps orjson's compact, non-ASCII-escaped output, which the Gemini web
requests (``f.req``, model headers) were built and tested with.
"""

import json
from json import JSONDecodeError
from typing import Any

__all__ = ["JSONDecodeError", "dumps", "loads"]

loads = json.loads


def dumps(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
