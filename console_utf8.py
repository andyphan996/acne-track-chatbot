"""Cho phép in tiếng Việt ra console Windows (mặc định cp1252 sẽ báo UnicodeEncodeError)."""

import sys


def enable() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


enable()
