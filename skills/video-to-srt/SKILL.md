---
name: Video to SRT
description: Create, clean, verify, and optionally translate SRT subtitles from any video or audio file using faster-whisper. Use when asked to transcribe a video, generate or fix subtitles, improve timing/coverage, or produce a translated SRT.
---

# Video to SRT

A fast, repeatable pipeline for turning video/audio into clean, well-timed SRT.
Designed for films, TV, lectures, interviews, and training videos.

Core idea: **two ASR passes + deterministic cleanup**, then verify. Do not
invent a new workflow each time.

## Fast path

1. **Check the environment** (once per machine):

```bash
python -c "import faster_whisper, ctranslate2, av; print('ok')"
ffmpeg -version
```

Any ffmpeg-readable input works, including audio-only files (`.mp3`, `.m4a`,
`.wav`, `.aac`). The script extracts 16 kHz mono audio itself, so an audio file
needs no pre-conversion and no separate script.

Environment gotchas seen on Windows:

- `open() got an unexpected keyword argument 'metadata_errors'` — PyAV 19
  removed that argument and faster-whisper 1.2.1 still passes it. Install
  `av<19`.
- The run dies right after `Numpy built with MINGW-W64 ... CRASHES ARE TO BE
  EXPECTED`, before any transcription. pip built numpy from source because no
  wheel exists for that Python. Install a wheel:
  `pip install --only-binary=:all: --upgrade "numpy>=2.1"`.
- `Library cublas64_12.dll is not found` on `--device cuda` — install
  `nvidia-cublas-cu12`; the script adds its `nvidia\cublas\bin` folder to PATH.
  Older GPUs may reject `float16`; use `--compute-type int8`.

2. **Transcribe** (use the Python that has faster-whisper):

```bash
python scripts/transcribe_media.py INPUT.mkv --language ja
```

3. **Clean** the result (removes loops, prompt leaks, boundary duplicates):

```bash
python scripts/transcribe_media.py INPUT.mkv \
  --from-srt INPUT.srt --suffix .clean --clean-only
```

4. **Recover missed speech** from the cleaned file:

```bash
python scripts/transcribe_media.py INPUT.mkv \
  --from-srt INPUT.clean.srt --suffix .gapfill --gap-retry-min 8
```

5. **Verify**:

```bash
python scripts/verify_srt.py INPUT.clean.gapfill.srt --expect-crlf
```

6. **Fix Windows player issues** if needed:

```bash
python scripts/fix_srt_encoding.py OUTPUT.srt
```

Stop when the SRT is good enough. Do not re-run the full transcription just to
clean one line.

## Language recipes

| Language | Flags |
|---|---|
| Japanese | `--language ja --max-line-chars 24 --beam-size 10` |
| Cantonese | `--language yue --max-line-chars 22` |
| Chinese | `--language zh --max-line-chars 22` |
| English | `--language en --max-line-chars 42 --beam-size 5` |
| Korean | `--language ko --max-line-chars 28` |
| Unknown | omit `--language`; check the detected language in the log |

Speed: `--beam-size 5` (default). Accuracy: `--beam-size 10`.
GPU memory: `--compute-type int8_float16` if float16 is tight.

## Non-negotiable rules

1. **Empty prompt and hotwords by default.** Long prompts and hotword lists
   are regurgitated during music/silence (`徳川幕府 江戸時代 国家…`,
   `thanks for watching…`). Add only verified proper nouns.
2. **VAD:** threshold 0.35, min silence 600 ms, speech pad 300 ms. The default
   2 s silence window creates 30–90 s cues.
3. **Word timestamps + cue splitting:** max 7 s, language-appropriate chars.
   Never ship 30–90 s blocks.
4. **`condition_on_previous_text=False`** to stop repetition.
5. **Gap retry is mandatory** for drama/film. Do not filter gap retry on
   `no_speech_prob`; real quiet speech scores high. Use `avg_logprob` (−0.9).
6. **Clean after ASR:** repetition, prompt leaks, exact junk, boundary dups.
   Removing a hallucination can expose real speech — gap-fill again.
7. **UTF-8 + CRLF.** LF-only SRT makes Windows Media Player show raw
   timestamps and mojibake.
8. **Verify structure** before declaring done: sequential indices, monotonic
   timestamps, no overlaps, no empty lines, block counts match (if translated).

## Cleanup loop

```text
transcribe -> clean -> gap-fill -> clean -> verify
```

Repeat only if:
- a large gap has audible dialogue,
- a repeated line reappears,
- a translated file's block count differs.

## Translation

Choose the method by job size:

- **One-off subtitle, mostly unique lines:** translate the SRT in context,
  50–100 cues at a time. Faster and better for fragments.
- **Repeated lines, strict names/glossary, multiple reviewers:** use the
  translation-ledger workflow (`translation_ledger_skill`).

Always verify the translated SRT against the source:

```bash
python scripts/verify_srt.py source.srt translated.srt --no-kana
```

Then fix encoding:

```bash
python scripts/fix_srt_encoding.py translated.srt
```

## Common failures and fixes

| Symptom | Cause | Fix |
|---|---|---|
| 30–90 s cues | VAD silence window too long | `--min-silence-ms 600` |
| Quiet lines missing | VAD dropped them | gap retry (`--gap-retry-min 8`) |
| Repeated lines | cross-segment conditioning | `condition_on_previous_text=False` |
| Prompt/hotword loops | long prompt/hotword list | empty prompt/hotwords + clean |
| Player shows raw SRT | LF-only line endings | `fix_srt_encoding.py` |
| Mojibake in player | UTF-8 read as ANSI | CRLF; add `--bom` if needed |
| Translation timestamps drift | rebuilt SRT | compare with `verify_srt.py A B` |
| Names wrong | ASR approximation | verify against a wiki/source, then global replace |

## Files in this skill

- `scripts/transcribe_media.py` — main ASR → SRT pipeline.
- `scripts/verify_srt.py` — structure/encoding checks, two-file comparison.
- `scripts/fix_srt_encoding.py` — UTF-8/CRLF/BOM normalization.
- `references/lessons.md` — deeper tuning notes and a full case study.

Run scripts with the project Python that has `faster_whisper` installed
(for example a project `.venv`). `ffmpeg` must be on `PATH` or passed with
`--ffmpeg`.
