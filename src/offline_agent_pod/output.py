"""Console output with fixed ASCII prefixes."""

import sys


def info(msg: str) -> None:
    print(f"INFO:  {msg}", flush=True)


def ok(msg: str) -> None:
    print(f"OK:    {msg}", flush=True)


def warn(msg: str) -> None:
    print(f"WARN:  {msg}", flush=True)


def error(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr, flush=True)


def hint(msg: str) -> None:
    print(f"       {msg}", flush=True)
