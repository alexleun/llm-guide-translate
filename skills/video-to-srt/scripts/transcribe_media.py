#!/usr/bin/env python3
"""
transcribe_media.py - fast, general video/audio -> SRT transcription.

Built for real-world media (films, TV, lectures, training videos) where the
default Whisper VAD either merges speech into 30-90 s blocks or drops quiet
lines.  It produces well-timed, clean SRT cues in one run, and can clean or
gap-fill an existing SRT without redoing everything.

Pipeline:
  1. ffmpeg -> 16 kHz mono WAV.
  2. faster-whisper with word timestamps and tuned VAD.
  3. Split Whisper segments into subtitle-sized cues.
  4. VAD-free gap-retry pass (recovers quiet/fast dialogue).
  5. Hallucination/repetition/prompt-leak/boundary-duplicate cleanup.
  6. UTF-8 CRLF SRT + TXT (+ optional word JSON).

Fast path:
  python transcribe_media.py INPUT.mkv --language ja
  python transcribe_media.py INPUT.mkv --from-srt INPUT.srt --clean-only
  python transcribe_media.py INPUT.mkv --from-srt INPUT.clean.srt --gap-retry-min 8

Language recipes:
  Japanese      --language ja --max-line-chars 24 --beam-size 10
  Cantonese     --language yue --max-line-chars 22
  Chinese       --language zh --max-line-chars 22
  English       --language en --max-line-chars 42 --beam-size 5
  Korean        --language ko --max-line-chars 28
  Auto          omit --language (check the detected language in the log)

Important defaults:
  * prompt/hotwords are EMPTY.  Long prompts and hotword lists are
    regurgitated during music/silence.  Add only verified names.
  * VAD threshold 0.35, min silence 600 ms, speech pad 300 ms.
  * condition_on_previous_text=False to stop repetition.
  * Gap retry ignores no_speech_prob (real quiet speech often has high nsp)
    and uses avg_logprob + repetition filters instead.
  * Output is UTF-8 with CRLF line endings for Windows players.

Examples:
  python transcribe_media.py movie.mkv --language ja
  python transcribe_media.py talk.mp4 --language en --max-line-chars 42
  python transcribe_media.py lesson.mkv --language yue --suffix .yue
  python transcribe_media.py movie.mkv --word-json
  python transcribe_media.py movie.mkv --from-srt movie.srt --clean-only
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass


# Keep the prompt and hotwords empty by default.  Whisper regurgitates both
# during music/silence (e.g. "徳川幕府 江戸時代 国家…").  Pass --prompt /
# --hotwords explicitly only when you have verified the result.
DEFAULT_PROMPT = ""
DEFAULT_HOTWORDS = ""

NOISE_RE = re.compile(
    r"^\s*[\[\(（【]?\s*"
    r"(music|applause|laughter|silence|noise|音楽|拍手|笑い声|沈黙|無音)"
    r"\s*[\]\)）】]?\s*$",
    re.IGNORECASE,
)
PUNCT_ONLY_RE = re.compile(r"^[\s\.,、。!?！？…・\-—―_~〜]+$")
HALLUCINATION_RE = re.compile(
    r"(ご視聴ありがとうございました|ご視聴ありがとうございます|"
    r"チャンネル登録|高評価|最後までご視聴|"
    r"字幕をご覧|字幕をご利用|ご覧いただきありがとうございます|"
    r"日本語の字幕|字幕を使って|"
    r"書き起こしてください|正確に書き起こ|"
    r"人名、藩名|人名、地名|官職名|句読点は|"
    r"家庭 藩主|映像 初音|詞・作曲・編曲|無業|概要欄|"
    r"thanks? (you )?for watching|like and subscribe|subscribe|"
    r"subtitles? by|transcribed by|amara\.org|https?://|www\.|"
    r"謝謝觀看|感谢观看|訂閱|订阅|字幕由)",
    re.IGNORECASE,
)

# Exact cue texts that are ASR/credit artifacts rather than dialogue.
EXACT_JUNK = {
    "ミ",
    "ク",
    "徳川幕府 江",
    "戸時代",
    "江戸時",
    "代 徳川",
    "詳細は概要欄をご覧ください。",
    "��고",
}
SENTENCE_END = ("。", "！", "？", "!", "?")


@dataclass
class Cue:
    start: float
    end: float
    text: str


def add_nvidia_dll_paths() -> None:
    """Add the .venv NVIDIA DLL folders to PATH, like transcribe_hk.py does."""
    venv_base = os.path.dirname(os.path.dirname(sys.executable))
    paths = [
        os.path.join(venv_base, "Lib", "site-packages", "nvidia", "cublas", "bin"),
        os.path.join(venv_base, "Lib", "site-packages", "nvidia", "cudnn", "bin"),
    ]
    existing = [p for p in paths if os.path.isdir(p)]
    if existing:
        os.environ["PATH"] = ";".join(existing) + ";" + os.environ.get("PATH", "")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    cublas = os.path.join(paths[0], "cublas64_12.dll")
    if not os.path.exists(cublas):
        print(
            "WARNING: cublas64_12.dll was not found in the .venv NVIDIA folder. "
            "GPU loading may fail; use --device cpu if needed.",
            file=sys.stderr,
        )


def format_timestamp(seconds: float) -> str:
    """Format seconds as SRT timestamp without the ,1000 rounding bug."""
    ms = max(0, int(round(float(seconds) * 1000.0)))
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def clean_text(text: str | None) -> str:
    if not text:
        return ""
    text = text.replace("\u3000", " ")
    text = re.sub(r"[\t\r\n]+", " ", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def visible_len(text: str) -> int:
    return len(re.sub(r"\s+", "", text or ""))


def is_noise_text(text: str) -> bool:
    text = clean_text(text)
    if not text:
        return True
    if NOISE_RE.match(text):
        return True
    if PUNCT_ONLY_RE.match(text):
        return True
    if HALLUCINATION_RE.search(text):
        return True
    if text in EXACT_JUNK:
        return True
    if is_prompt_loop(text):
        return True
    return False


PROMPT_LEAK_TERMS = (
    "徳川幕府",
    "江戸時代",
    "国家",
    "国務大臣",
    "財務省",
    "民主党",
    "人名",
    "藩名",
    "官職名",
)
PROMPT_LEAK_FRAGMENTS = ("徳川", "幕府", "江戸")


def is_prompt_loop(text: str) -> bool:
    """Detect the model regurgitating prompt/hotword vocabulary as a loop."""
    text = clean_text(text)
    core = re.sub(r"[\s、。,.!?！？…・「」『』（）()]", "", text)

    # A cue that is nothing but a prompt/hotword term is a leak fragment.
    if core in {"徳川幕府", "江戸時代", "国務大臣", "財務省", "民主党", "国家"}:
        return True

    if len(core) < 6:
        return False

    if "を舞台にした日本語" in text:
        return True

    strong_hits = sum(core.count(term) for term in PROMPT_LEAK_TERMS)
    if strong_hits >= 3:
        return True

    matched = sum(len(term) * core.count(term) for term in PROMPT_LEAK_TERMS)
    matched += sum(2 * core.count(term) for term in PROMPT_LEAK_FRAGMENTS)

    # A fragment like "幕府 江戸時代 国" is almost all prompt vocabulary.
    if strong_hits >= 1 and matched >= len(core) * 0.5:
        return True
    return False


def is_repetitive(text: str) -> bool:
    """Detect looping output such as '笑笑笑笑…' or repeated phrases."""
    core = re.sub(r"[\s、。,.!?！？…・「」『』（）()\[\]]", "", clean_text(text))
    if len(core) < 8:
        return False

    counts: dict[str, int] = {}
    for ch in core:
        counts[ch] = counts.get(ch, 0) + 1
    if max(counts.values()) / len(core) >= 0.5:
        return True

    for n in (2, 3, 4):
        required = 5 if n == 2 else (4 if n == 3 else 3)
        for i in range(0, len(core) - n + 1):
            pat = core[i : i + n]
            hits = core.count(pat)
            # Repeat of a short phrase covering half the line is a loop,
            # not natural dialogue (e.g. '藩主 家康 藩主 家康…').
            if hits >= required and len(pat) * hits >= len(core) * 0.5:
                return True
    return False


def find_ffmpeg(explicit: str | None) -> str:
    if explicit:
        return explicit
    local = Path(__file__).resolve().parent / "ffmpeg.exe"
    if local.exists():
        return str(local)
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise SystemExit(
        "ffmpeg was not found. Put ffmpeg.exe next to this script or pass --ffmpeg PATH."
    )


def extract_audio(media: Path, ffmpeg: str, wav_path: Path) -> None:
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(media),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    subprocess.run(cmd, check=True)


PARTICLES = set("はがをにでともへやのかねよな")
SMALL_KANA = set("っゃゅょぁぃぅぇぉゎヵヶー")


def join_word_text(words: list) -> str:
    """Join word tokens, inserting spaces between ASCII words when needed."""
    out = ""
    for w in words:
        t = w.word or ""
        if not t:
            continue
        if (
            out
            and not out[-1].isspace()
            and not t[0].isspace()
            and out[-1].isascii()
            and t[0].isascii()
            and (out[-1].isalnum() or out[-1] in ".,!?;:'\"")
            and (t[0].isalnum() or t[0] in ".,!?;:'\"")
        ):
            out += " "
        out += t
    return out


def buffer_text(buf: list) -> str:
    return clean_text(join_word_text(buf))


def buffer_duration(buf: list) -> float:
    if not buf:
        return 0.0
    start = float(buf[0].start if buf[0].start is not None else 0.0)
    end = float(buf[-1].end if buf[-1].end is not None else start)
    return max(0.0, end - start)


def break_reason(buf: list, next_word, args: argparse.Namespace) -> str | None:
    """Return why the current buffer should be closed before next_word."""
    if not buf:
        return None

    last_end = float(buf[-1].end if buf[-1].end is not None else 0.0)
    next_start = float(next_word.start if next_word.start is not None else last_end)
    next_text = next_word.word or ""
    next_end = float(next_word.end if next_word.end is not None else next_start + 0.2)
    if next_end <= next_start:
        next_end = next_start + 0.2

    if next_start - last_end >= args.gap_break and next_text[:1] not in SMALL_KANA:
        return "gap"

    text = buffer_text(buf)
    duration = buffer_duration(buf)

    if visible_len(text) + visible_len(next_text) > args.max_line_chars:
        return "chars"

    if (next_end - float(buf[0].start if buf[0].start is not None else next_start)) > args.max_line_duration:
        return "duration"

    if (
        visible_len(text) >= args.min_line_chars
        and text.rstrip().endswith(SENTENCE_END)
        and duration >= args.min_line_duration
    ):
        return "sentence"

    return None


def choose_split_index(buf: list, args: argparse.Namespace) -> int:
    """
    Choose the most natural break inside the buffer.

    Priority:
      1. after sentence-ending punctuation
      2. after Japanese comma / comma
      3. before a particle
      4. near the target character count
    Avoid splitting before small kana or the prolonged sound mark.
    """
    if len(buf) <= 1:
        return len(buf)

    target = max(args.min_line_chars, int(args.max_line_chars * 0.8))
    best_index = len(buf)
    best_score = -10_000.0

    for i in range(1, len(buf)):
        left = buf[:i]
        right = buf[i:]
        left_text = buffer_text(left)
        right_text = buffer_text(right)
        if visible_len(left_text) < args.min_line_chars or not right_text:
            continue

        score = -abs(visible_len(left_text) - target)
        last = left_text[-1]
        first = right_text[0]

        if last in SENTENCE_END:
            score += 100
        elif last in "、，,":
            score += 75
        elif last in "：:":
            score += 30

        if first in PARTICLES:
            score += 25
        if first in SMALL_KANA:
            score -= 90
        if last in PARTICLES:
            score += 8
        if re.match(r"[\u4e00-\u9fff]", last) and re.match(r"[\u3040-\u309f]", first):
            score -= 12

        if score > best_score:
            best_score = score
            best_index = i

    # If the chosen break would start the next cue with punctuation, attach it
    # to the previous cue instead.
    while best_index < len(buf) and buffer_text(buf[best_index:])[:1] in "、，,。！？!?":
        best_index += 1

    return max(1, min(best_index, len(buf)))


def split_text(text: str, max_chars: int) -> list[str]:
    """Split text at sentence punctuation, then by character count."""
    pieces = re.split(r"(?<=[。！？!?])", clean_text(text))
    result: list[str] = []
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if visible_len(piece) <= max_chars:
            result.append(piece)
            continue

        buf = ""
        for ch in piece:
            buf += ch
            if visible_len(buf) >= max_chars:
                result.append(buf)
                buf = ""
        if buf:
            result.append(buf)
    return result


def fallback_cues(segment, args: argparse.Namespace) -> list[Cue]:
    """Used only if word timestamps are missing."""
    text = clean_text(getattr(segment, "text", ""))
    if not text or is_noise_text(text):
        return []

    start = float(segment.start)
    end = float(segment.end)
    if end <= start:
        end = start + 0.5

    parts = split_text(text, args.max_line_chars)
    if len(parts) <= 1:
        return [Cue(start, end, text)]

    total = sum(max(1, visible_len(p)) for p in parts)
    cues: list[Cue] = []
    t = start
    for part in parts:
        duration = (end - start) * max(1, visible_len(part)) / total
        cue_end = min(end, t + max(0.4, duration))
        cues.append(Cue(t, cue_end, part))
        t = cue_end
    return cues


def segment_to_cues(segment, args: argparse.Namespace) -> list[Cue]:
    words = [w for w in (getattr(segment, "words", None) or []) if w.word and w.word.strip()]
    if not words:
        return fallback_cues(segment, args)

    cues: list[Cue] = []
    buf: list = []

    def emit(part: list) -> None:
        if not part:
            return
        text = buffer_text(part)
        if not text or is_noise_text(text) or is_repetitive(text):
            return
        start = float(part[0].start if part[0].start is not None else segment.start)
        end = float(part[-1].end if part[-1].end is not None else start + 0.2)
        cues.append(Cue(start, max(end, start + 0.05), text))

    for word in words:
        while buf:
            reason = break_reason(buf, word, args)
            if reason is None:
                break

            if reason == "gap":
                split_at = len(buf)
                # Never leave a dangling kanji/kana behind when the next word
                # is a continuation that starts with a small kana ("引" + "っ越し").
                next_text = word.word or ""
                if (
                    next_text[:1] in SMALL_KANA
                    and len(buf) >= 2
                    and visible_len(buffer_text(buf[-1:])) <= 2
                ):
                    split_at = len(buf) - 1
            else:
                split_at = choose_split_index(buf, args)

            split_at = max(1, min(split_at, len(buf)))
            emit(buf[:split_at])
            buf = buf[split_at:]

        buf.append(word)

    emit(buf)
    return cues


KANJI_RE = re.compile(r"[\u4e00-\u9fff]")
HIRAGANA_RE = re.compile(r"[\u3040-\u309f]")


def is_prefix_fragment(text: str) -> bool:
    """True for a very short kanji-leading fragment, e.g. the '中' in '中でも'."""
    text = clean_text(text)
    return 0 < visible_len(text) <= 2 and bool(KANJI_RE.search(text[-1:]))


def merge_short_cues(cues: list[Cue], args: argparse.Namespace) -> list[Cue]:
    cues = [
        c
        for c in cues
        if c.text and not is_noise_text(c.text) and not is_repetitive(c.text)
    ]
    merged: list[Cue] = []
    i = 0
    while i < len(cues):
        cue = cues[i]

        # A short fragment that continues into the next cue (e.g. "中" + "でも")
        # belongs with the next cue, not the previous one.  Forward-merge it and
        # adopt the next cue's real start time.
        if (
            is_prefix_fragment(cue.text)
            and i + 1 < len(cues)
            and HIRAGANA_RE.match((cues[i + 1].text or "")[:1])
        ):
            nxt = cues[i + 1]
            cues[i + 1] = Cue(
                nxt.start,
                max(nxt.end, nxt.start + 0.05),
                clean_text(cue.text + nxt.text),
            )
            i += 1
            continue

        if merged:
            prev = merged[-1]
            gap = cue.start - prev.end
            combined_text = clean_text(prev.text + cue.text)
            combined_duration = cue.end - prev.start

            if (
                (cue.end - cue.start) < args.min_line_duration
                and gap <= args.gap_break
                and combined_duration <= args.max_line_duration * 1.25
                and visible_len(combined_text) <= args.max_line_chars * 1.4
            ):
                prev.end = max(prev.end, cue.end)
                prev.text = combined_text
                i += 1
                continue

        merged.append(cue)
        i += 1
    return merged


def fix_overlaps(cues: list[Cue]) -> list[Cue]:
    cues = sorted(cues, key=lambda c: (c.start, c.end))
    result: list[Cue] = []
    last_end = 0.0
    for cue in cues:
        start = max(cue.start, last_end)
        end = max(cue.end, start + 0.05)
        result.append(Cue(start, end, cue.text))
        last_end = end
    return result


BOUNDARY_PUNCT = " \t、。,.!?！？…・「」『』（）()"


def trim_boundary_duplicates(cues: list[Cue]) -> list[Cue]:
    """Remove text repeated across a cue boundary (prefix/suffix overlap)."""
    cues = sorted(cues, key=lambda c: (c.start, c.end))
    for i, cue in enumerate(cues):
        text = cue.text

        if i > 0:
            prev = cues[i - 1]
            if 0.0 <= cue.start - prev.end <= 1.0:
                max_k = min(len(prev.text), len(text), 12)
                for k in range(max_k, 1, -1):
                    if prev.text.endswith(text[:k]):
                        text = text[k:].lstrip(BOUNDARY_PUNCT)
                        break

        if i + 1 < len(cues):
            nxt = cues[i + 1]
            if 0.0 <= nxt.start - cue.end <= 1.0:
                max_k = min(len(text), len(nxt.text), 12)
                for k in range(max_k, 1, -1):
                    if nxt.text.startswith(text[-k:]):
                        text = text[:-k].rstrip(BOUNDARY_PUNCT)
                        break

        cue.text = clean_text(text)

    return [c for c in cues if c.text and not is_noise_text(c.text)]


def clean_cues(cues: list[Cue], args: argparse.Namespace) -> list[Cue]:
    """Drop repetitive hallucinations and boundary duplicates from an SRT."""
    cues = [
        c
        for c in cues
        if c.text and not is_noise_text(c.text) and not is_repetitive(c.text)
    ]
    cues = fix_overlaps(cues)
    cues = merge_short_cues(cues, args)
    cues = trim_boundary_duplicates(cues)
    cues = fix_overlaps(cues)
    return cues


def find_gaps(
    cues: list[Cue],
    duration: float,
    min_gap: float,
    max_gap: float,
) -> list[tuple[float, float]]:
    """Find silent/untranscribed gaps between existing cues."""
    gaps: list[tuple[float, float]] = []
    prev_end = 0.0
    for cue in cues:
        if cue.start - prev_end >= min_gap:
            gaps.append((prev_end, cue.start))
        prev_end = max(prev_end, cue.end)

    # Retry gaps between cues.  max_gap bounds pathological cases (e.g. a
    # music-only stretch) while still allowing long missed-dialogue regions.
    return [
        (start, end)
        for start, end in gaps
        if 0 < (end - start) <= max_gap
    ]


def retry_gaps(
    model,
    audio,
    cues: list[Cue],
    args: argparse.Namespace,
    prompt: str | None,
    hotwords: str | None,
) -> tuple[list[Cue], int]:
    """
    Second pass: re-transcribe gaps between VAD cues with VAD disabled.

    This recovers quiet/fast dialogue that the VAD judged as non-speech, while
    keeping the first pass's protection against music/credits hallucinations.
    """
    if not args.retry_gaps or audio is None:
        return [], 0

    duration = len(audio) / 16000.0
    gaps = find_gaps(cues, duration, args.gap_retry_min, args.gap_retry_max)
    if not gaps:
        return [], 0

    retry_cues: list[Cue] = []
    total_gaps = len(gaps)
    for gap_index, (gap_start, gap_end) in enumerate(gaps, start=1):
        start = max(0.0, gap_start - args.gap_retry_pad)
        end = min(duration, gap_end + args.gap_retry_pad)
        if end - start < 0.5:
            continue

        if not args.quiet:
            print(
                f"[gap {gap_index}/{total_gaps}] "
                f"{format_timestamp(gap_start)} --> {format_timestamp(gap_end)} "
                f"({gap_end - gap_start:.1f}s)",
                flush=True,
            )

        clip = audio[int(start * 16000) : int(end * 16000)]
        segments, _info = model.transcribe(
            clip,
            language=args.language,
            task="transcribe",
            beam_size=max(5, args.beam_size // 2),
            best_of=max(5, args.best_of // 2),
            temperature=[0.0, 0.2, 0.4],
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
            condition_on_previous_text=False,
            initial_prompt=prompt or None,
            hotwords=hotwords or None,
            word_timestamps=True,
            vad_filter=False,
            hallucination_silence_threshold=2.0,
        )

        for segment in segments:
            if getattr(segment, "avg_logprob", 0.0) < args.gap_retry_logprob:
                continue
            if getattr(segment, "no_speech_prob", 0.0) > args.gap_retry_no_speech:
                continue

            text = clean_text(segment.text)
            if not text or is_noise_text(text) or is_repetitive(text):
                continue

            for cue in segment_to_cues(segment, args):
                cue.start += start
                cue.end += start
                cue.start = max(cue.start, gap_start)
                cue.end = min(cue.end, gap_end)
                if cue.end <= cue.start + 0.05:
                    continue
                if visible_len(cue.text) < args.gap_retry_min_chars:
                    continue
                if is_repetitive(cue.text):
                    continue
                if not args.quiet:
                    print(
                        f"    + {format_timestamp(cue.start)} "
                        f"{cue.text}",
                        flush=True,
                    )
                retry_cues.append(cue)

    # Drop duplicate lines that are already present at nearly the same time.
    def norm(t: str) -> str:
        return re.sub(r"[\s、。,.!?！？…・「」『』（）()]", "", t)

    filtered: list[Cue] = []
    for cue in retry_cues:
        nt = norm(cue.text)
        duplicate = any(
            norm(existing.text) == nt and abs(cue.start - existing.start) < 2.0
            for existing in cues
        )
        if not duplicate:
            filtered.append(cue)

    return filtered, len(gaps)


def timestamp_to_seconds(value: str) -> float:
    h, m, rest = value.strip().split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def read_srt_cues(path: Path) -> list[Cue]:
    """Load an existing SRT so gap retry can fill it without a full re-run."""
    text = path.read_text(encoding="utf-8-sig")
    ts_re = re.compile(r"(\d\d:\d\d:\d\d,\d\d\d)\s*-->\s*(\d\d:\d\d:\d\d,\d\d\d)")
    cues: list[Cue] = []
    cur_start: float | None = None
    cur_end: float | None = None
    buf: list[str] = []

    for line in text.splitlines():
        m = ts_re.search(line)
        if m:
            cur_start = timestamp_to_seconds(m.group(1))
            cur_end = timestamp_to_seconds(m.group(2))
            buf = []
            continue
        if cur_start is not None:
            if line.strip() == "":
                t = clean_text("".join(buf))
                if t and not is_noise_text(t):
                    cues.append(Cue(cur_start, cur_end, t))
                cur_start = None
                buf = []
            else:
                buf.append(line.strip())

    if cur_start is not None:
        t = clean_text("".join(buf))
        if t and not is_noise_text(t):
            cues.append(Cue(cur_start, cur_end, t))
    return cues


def write_srt(cues: list[Cue], path: Path) -> None:
    # CRLF is required by some Windows players (e.g. Media Player); LF-only
    # files can be shown as raw text instead of parsed subtitles.
    with path.open("w", encoding="utf-8", newline="\r\n") as f:
        for i, cue in enumerate(cues, start=1):
            start = max(0.0, cue.start)
            end = max(start + 0.05, cue.end)
            f.write(f"{i}\n{format_timestamp(start)} --> {format_timestamp(end)}\n{cue.text}\n\n")


def write_txt(cues: list[Cue], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\r\n") as f:
        for cue in cues:
            f.write(
                f"[{format_timestamp(cue.start)} --> {format_timestamp(cue.end)}] "
                f"{cue.text}\n"
            )


def write_word_json(
    path: Path,
    media: Path,
    args: argparse.Namespace,
    info,
    raw_segments: list,
    cues: list[Cue],
) -> None:
    data = {
        "source": str(media),
        "language": getattr(info, "language", args.language),
        "language_probability": getattr(info, "language_probability", None),
        "model": args.model,
        "options": {
            "beam_size": args.beam_size,
            "best_of": args.best_of,
            "vad": not args.no_vad,
            "vad_threshold": args.vad_threshold,
            "min_silence_ms": args.min_silence_ms,
            "speech_pad_ms": args.speech_pad_ms,
            "max_line_duration": args.max_line_duration,
            "max_line_chars": args.max_line_chars,
        },
        "cues": [
            {"id": i, "start": c.start, "end": c.end, "text": c.text}
            for i, c in enumerate(cues, start=1)
        ],
        "raw_segments": [
            {
                "id": i,
                "start": s.start,
                "end": s.end,
                "text": clean_text(s.text),
                "avg_logprob": getattr(s, "avg_logprob", None),
                "no_speech_prob": getattr(s, "no_speech_prob", None),
                "words": [
                    {
                        "start": w.start,
                        "end": w.end,
                        "word": w.word,
                        "probability": getattr(w, "probability", None),
                    }
                    for w in (getattr(s, "words", None) or [])
                ],
            }
            for i, s in enumerate(raw_segments, start=1)
        ],
    }
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_model(args: argparse.Namespace):
    import ctranslate2
    from faster_whisper import WhisperModel

    device = args.device
    if device == "auto":
        device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"

    compute_type = args.compute_type
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"

    print(f"Loading model {args.model!r} on {device} ({compute_type})...")
    return WhisperModel(
        args.model,
        device=device,
        compute_type=compute_type,
        cpu_threads=args.cpu_threads if device == "cpu" else 0,
    )


def transcribe_one(
    model,
    media: Path,
    args: argparse.Namespace,
    ffmpeg: str,
) -> None:
    out_dir = Path(args.output_dir) if args.output_dir else media.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = media.stem
    srt_path = out_dir / f"{stem}{args.suffix}.srt"
    txt_path = out_dir / f"{stem}{args.suffix}.txt"
    json_path = out_dir / f"{stem}{args.suffix}.words.json"

    if not args.overwrite and srt_path.exists():
        print(f"SKIP existing output: {srt_path}")
        return

    if args.clean_only:
        if not args.from_srt:
            raise SystemExit("--clean-only requires --from-srt PATH")
        base = Path(args.from_srt)
        if not base.is_absolute():
            base = media.parent / base
        print(f"\nCleaning existing SRT: {base}")
        print(f"Output SRT:            {srt_path}")
        cues = read_srt_cues(base)
        print(f"Loaded {len(cues)} cues.")
        before = len(cues)
        cues = clean_cues(cues, args)
        write_srt(cues, srt_path)
        write_txt(cues, txt_path)
        print(f"Cleaned cues: {before} -> {len(cues)}")
        total_speech = sum(c.end - c.start for c in cues)
        print(f"Speech time: {format_timestamp(total_speech)}")
        print(f"Saved: {srt_path}")
        print(f"Saved: {txt_path}")
        return

    print(f"\nTranscribing: {media}")
    print(f"Output SRT:   {srt_path}")

    prompt = args.prompt
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip()

    hotwords = args.hotwords
    if args.hotwords_file:
        hotwords = Path(args.hotwords_file).read_text(encoding="utf-8").strip()

    vad_parameters = None
    if not args.no_vad:
        vad_parameters = dict(
            threshold=args.vad_threshold,
            neg_threshold=max(0.01, args.vad_threshold - 0.15),
            min_speech_duration_ms=args.min_speech_ms,
            min_silence_duration_ms=args.min_silence_ms,
            speech_pad_ms=args.speech_pad_ms,
        )

    with tempfile.TemporaryDirectory(prefix="transcribe_jp_") as tmp:
        wav_path = Path(tmp) / f"{stem}.16k.wav"
        if args.keep_wav:
            wav_path = out_dir / f"{stem}.16k.wav"
        print("Extracting 16 kHz mono audio...")
        extract_audio(media, ffmpeg, wav_path)

        raw_segments: list = []
        info = None
        cues: list[Cue] = []

        if args.from_srt:
            base = Path(args.from_srt)
            if not base.is_absolute():
                base = media.parent / base
            print(f"Loading existing cues: {base}")
            cues = read_srt_cues(base)
            print(f"Loaded {len(cues)} cues; skipping first pass.")
        else:
            print("Running Whisper transcription...")
            segments, info = model.transcribe(
                str(wav_path),
                language=args.language,
                task="transcribe",
                beam_size=args.beam_size,
                best_of=args.best_of,
                patience=1.0,
                length_penalty=1.0,
                repetition_penalty=args.repetition_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
                temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                compression_ratio_threshold=2.4,
                log_prob_threshold=-1.0,
                no_speech_threshold=0.6,
                condition_on_previous_text=False,
                prompt_reset_on_temperature=0.5,
                initial_prompt=prompt or None,
                hotwords=hotwords or None,
                word_timestamps=True,
                vad_filter=not args.no_vad,
                vad_parameters=vad_parameters,
                hallucination_silence_threshold=2.0,
            )

            print(
                f"Detected language: {info.language} "
                f"(probability {info.language_probability:.3f})"
            )
            if not args.language:
                args.language = info.language

            for segment in segments:
                raw_segments.append(segment)
                text = clean_text(segment.text)
                if text and not is_noise_text(text) and not args.quiet:
                    print(
                        f"[{format_timestamp(segment.start)} --> "
                        f"{format_timestamp(segment.end)}] {text}"
                    )
                cues.extend(segment_to_cues(segment, args))

        retry_count = 0
        if args.retry_gaps:
            from faster_whisper.audio import decode_audio

            print("Decoding audio for gap retry...")
            audio = decode_audio(str(wav_path), sampling_rate=16000)
            extra_cues, retry_count = retry_gaps(
                model, audio, cues, args, prompt, hotwords
            )
            if extra_cues:
                cues.extend(extra_cues)
                print(
                    f"Gap retry recovered {len(extra_cues)} extra cues "
                    f"from {retry_count} gap(s)."
                )
            else:
                print(f"Gap retry checked {retry_count} gap(s); no extra cues.")

        cues = merge_short_cues(cues, args)
        cues = fix_overlaps(cues)

        if not cues:
            print("WARNING: No speech cues were produced.", file=sys.stderr)

        write_srt(cues, srt_path)
        write_txt(cues, txt_path)
        if args.word_json:
            write_word_json(json_path, media, args, info, raw_segments, cues)

        total_speech = sum(c.end - c.start for c in cues)
        max_cue = max((c.end - c.start for c in cues), default=0.0)
        avg_cue = total_speech / len(cues) if cues else 0.0

        print(f"Raw Whisper segments: {len(raw_segments)}")
        print(f"Final subtitle cues:  {len(cues)}")
        print(f"Speech time:          {format_timestamp(total_speech)}")
        print(f"Average cue length:   {avg_cue:.2f}s")
        print(f"Longest cue:          {max_cue:.2f}s")
        print(f"Saved: {srt_path}")
        print(f"Saved: {txt_path}")
        if args.word_json:
            print(f"Saved: {json_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "General video/audio -> SRT transcription using faster-whisper, "
            "with VAD tuning, gap retry, and hallucination cleanup."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("files", nargs="+", help="Video/audio files or wildcards.")
    parser.add_argument(
        "--model",
        default="large-v3",
        help=(
            "Whisper model name or local CTranslate2 model path. "
            "A fine-tuned CTranslate2 model can also be supplied."
        ),
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Whisper language code (ja, yue, zh, en, ko...). Omit to auto-detect.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Inference device.",
    )
    parser.add_argument(
        "--compute-type",
        choices=["auto", "float16", "int8_float16", "int8", "float32"],
        default="auto",
        help="CTranslate2 compute type.",
    )
    parser.add_argument("--cpu-threads", type=int, default=0, help="CPU threads (0 = auto).")
    parser.add_argument("--beam-size", type=int, default=5, help="Beam size.")
    parser.add_argument("--best-of", type=int, default=5, help="Best-of candidates.")
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0)

    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help=(
            "Optional initial prompt. Empty by default: long prompts are "
            "regurgitated during music/silence. Use --prompt '' to disable."
        ),
    )
    parser.add_argument("--prompt-file", default=None, help="Read the prompt from a UTF-8 file.")
    parser.add_argument(
        "--hotwords",
        default=DEFAULT_HOTWORDS,
        help=(
            "Optional hotwords/names. Empty by default to avoid prompt-leak "
            "loops. Use --hotwords '' to disable."
        ),
    )
    parser.add_argument("--hotwords-file", default=None, help="Read hotwords from a UTF-8 file.")

    parser.add_argument("--no-vad", action="store_true", help="Disable VAD filtering.")
    parser.add_argument("--vad-threshold", type=float, default=0.35)
    parser.add_argument("--min-speech-ms", type=int, default=200)
    parser.add_argument("--min-silence-ms", type=int, default=600)
    parser.add_argument("--speech-pad-ms", type=int, default=300)

    parser.add_argument(
        "--retry-gaps",
        action="store_true",
        dest="retry_gaps",
        help=(
            "Second pass: re-transcribe gaps between VAD cues without VAD to "
            "recover quiet/fast dialogue. Recommended for movies."
        ),
    )
    parser.add_argument(
        "--no-retry-gaps",
        action="store_false",
        dest="retry_gaps",
        help="Disable the gap retry pass.",
    )
    parser.set_defaults(retry_gaps=True)
    parser.add_argument("--gap-retry-min", type=float, default=2.0)
    parser.add_argument(
        "--gap-retry-max",
        type=float,
        default=300.0,
        help="Do not retry gaps longer than this many seconds.",
    )
    parser.add_argument("--gap-retry-pad", type=float, default=0.25)
    parser.add_argument(
        "--gap-retry-min-chars",
        type=int,
        default=3,
        help="Discard gap-retry cues shorter than this many characters.",
    )
    parser.add_argument(
        "--gap-retry-logprob",
        type=float,
        default=-0.9,
        help="Discard gap-retry segments below this average log probability.",
    )
    parser.add_argument(
        "--gap-retry-no-speech",
        type=float,
        default=1.0,
        help=(
            "Discard gap-retry segments above this no-speech probability. "
            "1.0 effectively disables the check; VAD-free speech often has a "
            "high no_speech_prob even when the text is real."
        ),
    )

    parser.add_argument(
        "--max-line-duration",
        type=float,
        default=7.0,
        help="Maximum seconds per subtitle cue.",
    )
    parser.add_argument(
        "--max-line-chars",
        type=int,
        default=32,
        help=(
            "Maximum visible characters per subtitle cue. Use ~24 for Japanese, "
            "~22 for Chinese, ~42 for English, ~28 for Korean."
        ),
    )
    parser.add_argument(
        "--min-line-duration",
        type=float,
        default=0.8,
        help="Merge cues shorter than this into a neighbour when possible.",
    )
    parser.add_argument(
        "--min-line-chars",
        type=int,
        default=5,
        help="Do not break on sentence punctuation below this length.",
    )
    parser.add_argument(
        "--gap-break",
        type=float,
        default=1.2,
        help="Break a cue when the pause before the next word is at least this long.",
    )

    parser.add_argument(
        "--suffix",
        default="",
        help="Output filename suffix (e.g. .ja, .yue). Empty = <stem>.srt.",
    )
    parser.add_argument("--output-dir", default=None, help="Output directory.")
    parser.add_argument(
        "--from-srt",
        default=None,
        help=(
            "Skip the first transcription pass, load cues from this SRT "
            "(relative to the media file), and only run gap retry. "
            "Useful for quickly filling a previous SRT."
        ),
    )
    parser.add_argument(
        "--clean-only",
        action="store_true",
        help=(
            "Only clean the SRT given by --from-srt: remove repetitive "
            "hallucinations and boundary duplicates. Skips model/audio work."
        ),
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_false",
        dest="overwrite",
        help="Skip if the output SRT already exists.",
    )
    parser.set_defaults(overwrite=True)
    parser.add_argument("--word-json", action="store_true", help="Write word-level JSON.")
    parser.add_argument("--keep-wav", action="store_true", help="Keep the extracted 16 kHz WAV.")
    parser.add_argument("--quiet", action="store_true", help="Do not print every segment.")
    parser.add_argument("--ffmpeg", default=None, help="Path to ffmpeg.exe.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    add_nvidia_dll_paths()

    media_files: list[Path] = []
    for pattern in args.files:
        matched = glob.glob(pattern)
        if matched:
            media_files.extend(Path(p) for p in matched)
        else:
            candidate = Path(pattern)
            if candidate.exists():
                media_files.append(candidate)
            else:
                print(f"Warning: No files matched {pattern!r}", file=sys.stderr)

    if not media_files:
        raise SystemExit("No valid media files found.")

    if args.clean_only:
        if not args.from_srt:
            raise SystemExit("--clean-only requires --from-srt PATH")
        for idx, media in enumerate(media_files, start=1):
            print(f"\n[{idx}/{len(media_files)}] {media}")
            transcribe_one(None, media, args, "")
        print("\nAll files completed.")
        return

    ffmpeg = find_ffmpeg(args.ffmpeg)
    model = load_model(args)

    for idx, media in enumerate(media_files, start=1):
        print(f"\n[{idx}/{len(media_files)}] {media}")
        try:
            transcribe_one(model, media, args, ffmpeg)
        except KeyboardInterrupt:
            print("\nInterrupted by user.", file=sys.stderr)
            raise SystemExit(130)
        except Exception as exc:
            print(f"ERROR processing {media}: {exc}", file=sys.stderr)

    print("\nAll files completed.")


if __name__ == "__main__":
    main()
