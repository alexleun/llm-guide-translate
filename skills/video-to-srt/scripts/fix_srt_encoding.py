#!/usr/bin/env python3
"""Normalize SRT encoding and line endings.

Default output is UTF-8 without BOM and CRLF (Windows Media Player friendly).

Examples:
  python fix_srt_encoding.py movie.srt
  python fix_srt_encoding.py movie.srt --bom
  python fix_srt_encoding.py movie.srt --lf
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    ap = argparse.ArgumentParser(description="Normalize SRT encoding/line endings.")
    ap.add_argument("files", nargs="+", help="SRT files to normalize")
    ap.add_argument("--bom", action="store_true", help="Write a UTF-8 BOM")
    ap.add_argument("--lf", action="store_true", help="Use LF instead of CRLF")
    ap.add_argument(
        "--input-encoding",
        default="utf-8-sig",
        help="Encoding used to read the input (default: utf-8-sig)",
    )
    ap.add_argument("--dry-run", action="store_true", help="Show what would change")
    args = ap.parse_args()

    newline = "\n" if args.lf else "\r\n"
    encoding = "utf-8-sig" if args.bom else "utf-8"

    for name in args.files:
        path = Path(name)
        raw = path.read_bytes()
        before_bom = raw[:3] == b"\xef\xbb\xbf"
        before_crlf = raw.count(b"\r\n")
        before_lone_lf = raw.count(b"\n") - before_crlf

        text = raw.decode(args.input_encoding)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if newline == "\r\n":
            text = text.replace("\n", "\r\n")

        if args.dry_run:
            print(
                f"{path.name}: bom {before_bom}->{args.bom}, "
                f"lone_lf {before_lone_lf}->0, crlf {before_crlf}->{text.count(chr(13) + chr(10))}"
            )
            continue

        with path.open("w", encoding=encoding, newline=newline) as f:
            f.write(text)

        print(
            f"normalized {path.name}: encoding={encoding} "
            f"newline={'LF' if args.lf else 'CRLF'}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
