#!/usr/bin/env python3
"""Download the models.dev catalog for the OpenCode image.

Usage: fetch_catalog.py URL TARGET

Writes an empty catalog and a one-line warning if the download fails; the
local llama.cpp provider does not need the catalog.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from typing import Callable

# The default User-Agent of urllib (Python-urllib/3.x) is rejected with 403
USER_AGENT = "offline-agent-pod-build"
EMPTY_CATALOG = b"{}\n"


def fetch(url: str, opener: Callable = urllib.request.urlopen, timeout: float = 60) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with opener(request, timeout=timeout) as response:
        data = response.read()
    # An HTML error page is not a catalog
    json.loads(data)
    return data


def main(argv: list[str], opener: Callable = urllib.request.urlopen) -> int:
    if len(argv) != 2:
        print("usage: fetch_catalog.py URL TARGET", file=sys.stderr)
        return 2
    url, target = argv
    try:
        data = fetch(url, opener)
    except (OSError, ValueError) as exc:
        print(f"WARN: model catalog not downloaded from {url} ({exc}), using an empty one", file=sys.stderr)
        data = EMPTY_CATALOG
    with open(target, "wb") as fh:
        fh.write(data)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
