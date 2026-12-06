#!/usr/bin/env python3
"""Verify SRT structure, timestamps, and encoding.

Examples:
  python verify_srt.py movie.srt
  python verify_srt.py movie.srt --expect-crlf
  python verify_srt.py source.srt output.srt
  python verify_srt.py zh.srt --no-kana
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TS_RE = re.compile(
    r"^(\d\d):(\d\d):(\d\d),(\d\d\d)\s*-->\s*(\d\d):(\d\d):(\d\d),(\d\d\d)$"
)
KANA_RE = re.compile(r"[\u3040-\u30ff]")
CORRUPT_RE = re.compile(r"\ufffd")


def to_seconds(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt(path: Path) -> tuple[list[dict], list[str], dict]:
    raw = path.read_bytes()
    errors: list[str] = []

    bom = raw[:3] == b"\xef\xbb\xbf"
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        errors.append(f"not valid UTF-8: {exc}")
        text = raw.decode("utf-8", errors="replace")

    crlf = raw.count(b"\r\n")
    lf = raw.count(b"\n")
    lone_lf = lf - crlf

    lines = text.splitlines()
    blocks: list[dict] = []
    i = 0
    expected = 1
    prev_end = -1.0

    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue

        if not lines[i].strip().isdigit():
            errors.append(f"line {i + 1}: expected block index, got {lines[i]!r}")
            break

        index = int(lines[i].strip())
        if index != expected:
            errors.append(f"line {i + 1}: index {index}, expected {expected}")

        if i + 1 >= len(lines):
            errors.append(f"block {expected}: missing timestamp line")
            break

        m = TS_RE.match(lines[i + 1].strip())
        if not m:
            errors.append(f"line {i + 2}: bad timestamp {lines[i + 1]!r}")
            break

        start = to_seconds(*m.groups()[:4])
        end = to_seconds(*m.groups()[4:])
        if end < start:
            errors.append(f"block {expected}: end < start ({start:.3f} > {end:.3f})")
        if start < prev_end - 0.001:
            errors.append(
                f"block {expected}: overlaps/unsorted ({start:.3f} < {prev_end:.3f})"
            )
        prev_end = max(prev_end, end)

        i += 2
        text_lines: list[str] = []
        while i < len(lines) and lines[i].strip():
            text_lines.append(lines[i].strip())
            i += 1

        body = "".join(text_lines).strip()
        if not body:
            errors.append(f"block {expected}: empty text")

        blocks.append(
            {
                "index": expected,
                "start": start,
                "end": end,
                "text": body,
            }
        )
        expected += 1

    return blocks, errors, {"bom": bom, "crlf": crlf, "lone_lf": lone_lf}


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify SRT structure/encoding.")
    ap.add_argument("srt", help="SRT file to verify")
    ap.add_argument("other", nargs="?", help="Optional second SRT for structure comparison")
    ap.add_argument("--expect-crlf", action="store_true", help="Fail on LF-only line endings")
    ap.add_argument("--no-kana", action="store_true", help="Fail if kana is present in text")
    args = ap.parse_args()

    path = Path(args.srt)
    blocks, errors, enc = parse_srt(path)

    print(f"file       {path.name}")
    print(f"blocks     {len(blocks)}")
    print(f"bom        {enc['bom']}")
    print(f"crlf       {enc['crlf']}")
    print(f"lone_lf    {enc['lone_lf']}")

    if args.expect_crlf and enc["lone_lf"]:
        errors.append(f"LF-only line endings found ({enc['lone_lf']} lines)")

    if args.no_kana:
        kana = [(b["index"], b["text"]) for b in blocks if KANA_RE.search(b["text"])]
        if kana:
            errors.append(f"kana found in {len(kana)} block(s)")
            for idx, text in kana[:10]:
                print(f"  kana block {idx}: {text[:60]}")

    corrupt = [(b["index"], b["text"]) for b in blocks if CORRUPT_RE.search(b["text"])]
    if corrupt:
        errors.append(f"replacement character found in {len(corrupt)} block(s)")

    if args.other:
        other_path = Path(args.other)
        other_blocks, other_errors, _ = parse_srt(other_path)
        errors.extend(f"{other_path.name}: {e}" for e in other_errors)
        print(f"other      {other_path.name} ({len(other_blocks)} blocks)")
        if len(blocks) != len(other_blocks):
            errors.append(
                f"block count differs: {len(blocks)} vs {len(other_blocks)}"
            )
        else:
            diffs = 0
            for a, b in zip(blocks, other_blocks):
                if abs(a["start"] - b["start"]) > 0.001 or abs(a["end"] - b["end"]) > 0.001:
                    diffs += 1
            print(f"timestamp_diffs {diffs}")
            if diffs:
                errors.append(f"{diffs} timestamp difference(s)")

    if errors:
        print("\nFAIL")
        for e in errors[:30]:
            print("  -", e)
        if len(errors) > 30:
            print(f"  ... and {len(errors) - 30} more")
        return 1

    print("\nPASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
