# Video → SRT: field notes

These are the lessons from producing a 2-hour Japanese film subtitle and a
Traditional Chinese translation. They generalize to films, TV, lectures,
training videos, and interviews.

## 1. Environment check (do this first)

```bash
python -c "import faster_whisper, ctranslate2, av; print('ok')"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
ffmpeg -version
```

If CUDA fails, add the NVIDIA DLL folders from the venv to `PATH`:

```text
<venv>/Lib/site-packages/nvidia/cublas/bin
<venv>/Lib/site-packages/nvidia/cudnn/bin
```

The script does this automatically on Windows.

## 2. Probe the media once

```bash
ffmpeg -hide_banner -i input.mkv
```

Record duration, audio sample rate, channels, and whether the audio is mono.
The script always extracts 16 kHz mono PCM, so the source format only matters
for disk space and trimming.

## 3. Why the default pipeline fails

Whisper's default VAD uses a 2-second silence window. In drama this merges
multiple lines into one 30–90 s segment. The result is:

- one subtitle block covering minutes of video,
- text that drifts ahead/behind the audio,
- missed quiet or fast lines.

Fix: lower the VAD threshold and shorten the silence window, then split the
result with word timestamps.

Recommended VAD:

```text
threshold            0.35
min_speech_ms        200
min_silence_ms       600
speech_pad_ms        300
```

Do not go below ~0.25 unless the audio is very clean; music and room tone start
to register as speech.

## 4. The two-pass rule

A single pass cannot both be conservative (avoid hallucination) and complete
(recover quiet lines). Use two passes:

1. **VAD pass** — normal transcription with VAD on.
2. **Gap retry** — re-transcribe the gaps between cues with VAD off.

Gap retry details that matter:

- Give the gap **pre-roll** (about 4–5 s) so Whisper has sentence context.
  Starting mid-word causes it to hallucinate.
- Clamp recovered cues to the gap; drop cues that end before the gap starts.
- **Do not filter on `no_speech_prob`**. Real quiet speech often has
  `no_speech_prob` 0.6–0.9. Filter on `avg_logprob` (about −0.9 or better) and
  on repetition/hallucination patterns instead.
- Chunk long gaps if needed; 20–30 s windows work well.

## 5. Hallucination patterns

Whisper large-v3 invents text in music, silence, and credits. Common forms:

- Repeated phrase loops: `藩主 家康 藩主 家康…`, `何?何?何?…`, `笑笑笑…`
- Prompt/hotword leakage: the initial prompt or hotword list appears verbatim,
  e.g. `徳川幕府 江戸時代 国家 民主党…`
- Boilerplate: `ご視聴ありがとうございました`, `チャンネル登録`,
  `thanks for watching`, `subscribe`, `subtitles by`, `amara.org`
- Partial junk: single characters, `……`, or a stray particle.

Mitigations, in order:

1. **Empty prompt and hotwords by default.** They are the number-one cause of
   long leak loops. Add only verified proper nouns, and re-check the result.
2. `condition_on_previous_text=False`.
3. In the first pass, keep `no_speech_threshold=0.6` and
   `log_prob_threshold=-1.0`.
4. Clean the SRT afterwards:
   - repetition detector (character and n-gram coverage),
   - prompt-leak detector (density of prompt terms),
   - exact-junk set,
   - boundary duplicate trimming.
5. Re-run gap retry after cleaning: removing a hallucination creates a gap that
   may contain real speech.

## 6. Cue splitting

Use word timestamps and split on:

- sentence punctuation (`。！？!?`),
- commas (`、，,`),
- a pause before the next word (`gap_break`, default 1.2 s),
- maximum duration (7 s),
- maximum visible characters.

Per-language character budgets:

| Language | Max chars | Notes |
|---|---:|---|
| Japanese | 22–26 | no spaces; avoid splitting before small kana `っゃゅょー` |
| Chinese | 20–24 | no spaces |
| English | 38–45 | keep spaces; avoid orphan words |
| Korean | 26–32 | spaces between eojeol |

Never leave a single kanji/particle alone at a cue boundary. If a cue ends with
a fragment that continues in the next word (`引` + `っ越し`), merge forward.

## 7. Encoding and players

Windows Media Player and some hardware players require:

- UTF-8 (BOM optional; the old working files had no BOM),
- **CRLF** line endings.

If the file is LF-only, the player may show raw block indexes and timestamps,
and UTF-8 text may appear as mojibake (`?亂??抬?`). Convert with
`scripts/fix_srt_encoding.py`.

## 8. Translation: ledger vs direct

The ledger is valuable when:

- many lines repeat,
- a glossary/name consistency matters,
- several people translate chunks,
- you need an auditable source→target map.

The ledger is overkill when:

- you translate one subtitle once,
- most lines are unique,
- you need scene context to disambiguate fragments.

For a one-off translation, translate the SRT **in context** (50–100 cues at a
time) and verify structure. For repeated lines/glossary jobs, use the
translation-ledger workflow:

```bash
extract_ledger.py source.srt -o ledger.jsonl --map source_map.jsonl --format srt
plan_chunks.py ledger.jsonl --size 100
fill_ledger_from_table.py ledger.jsonl --table batch_001.tsv --status reviewed
validate_ledger.py ledger.jsonl --glossary glossary.json
apply_ledger_srt.py source.srt --ledger ledger.jsonl --output target.srt
verify_srt_structure.py source.srt target.srt
```

Translation QA:

- block count and timestamps identical (`diffs=0`),
- no source-language kana/characters left in the target,
- no empty lines,
- proper nouns consistent,
- fragments translated consistently with their neighbours.

## 9. Performance

- `--beam-size 5` is a good default; use 10 for difficult audio.
- `--compute-type int8_float16` can be faster than float16 on some GPUs.
- `--from-srt ... --clean-only` skips model/audio work entirely.
- Reuse an extracted WAV if you will run multiple experiments.
- Batched inference (`BatchedInferencePipeline`) can be 2–4× faster but has
  word-timestamp caveats; test before relying on it.

## 10. Final checklist

```text
[ ] language explicit (or auto-detect checked)
[ ] prompt/hotwords empty unless verified
[ ] VAD threshold ~0.35, min_silence ~600 ms
[ ] gap retry ran
[ ] no repetition loops
[ ] no prompt leaks
[ ] no 30–90 s cues
[ ] UTF-8 + CRLF
[ ] verify_srt.py PASS
[ ] translation timestamps identical to source (if translated)
```

## 11. Case study: 2-hour Japanese film

What worked:

- large-v3, float16, beam 10 for the first pass; beam 5 for gap retry.
- VAD 0.35 / 600 ms / 300 ms.
- Word timestamps and 7 s / 24-char cues.
- Gap retry with 8 s minimum gap, 300 s maximum, logprob −0.9.
- Empty prompt/hotwords after discovering `徳川幕府 江戸時代 国家 民主党…` loops.
- Cleaning removed ~130 hallucination cues; a second gap-fill recovered real
  dialogue exposed by the cleanup.
- CRLF conversion fixed Media Player.

What to avoid:

- Long Japanese prompt listing names and genre terms.
- Hotword lists during music/silence.
- `no_speech_prob` filtering in gap retry.
- Trusting a single pass.
- LF-only SRT on Windows.
