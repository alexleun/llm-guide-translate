# llm-guide-translate

A practical toolkit for LLM-assisted translation and subtitle creation.

It has two independent parts:

1. **Text translation** — translate long novels and documents with a local LLM
   (LM Studio, Ollama, or any OpenAI-compatible API) while keeping an
   LLM-generated translation guide/glossary for consistency.
2. **Video → SRT** — an OpenCode skill that turns video/audio into clean,
   well-timed subtitles using faster-whisper, tuned VAD, a VAD-free gap-retry
   pass, and hallucination cleanup.

## Repository layout

```text
.
├── main.py                      # main novel/document translator
├── tools/
│   ├── audit.py                 # LLM audit/correction of a translation JSON
│   ├── cn2big5.py               # Simplified -> Traditional Chinese
│   └── epub2txt.py              # EPUB -> TXT
├── downloaders/
│   ├── kakuyomu_jp_novel_downloader.py
│   └── web_context_download.py
├── skills/
│   └── video-to-srt/
│       ├── SKILL.md
│       ├── requirements.txt
│       ├── scripts/
│       │   ├── transcribe_media.py
│       │   ├── verify_srt.py
│       │   └── fix_srt_encoding.py
│       └── references/
│           └── lessons.md
├── legacy/
│   └── all_json.py              # old batch translator (requires Trans2Chinese)
├── opencode.json                # makes ./skills discoverable by OpenCode
├── requirements.txt
├── LICENSE
└── README.md
```

## Part 1 — Text translation

Translate a large text file chunk by chunk using a local LLM. The script builds
a **translation guide** (document type, style, terminology, confirmed names)
and includes it in every chunk prompt so names and terms stay consistent.

### Requirements

- Python 3.9+
- A running local LLM API (LM Studio, Ollama, or OpenAI-compatible)
- Dependencies:

```bash
pip install -r requirements.txt
```

### Setup

Edit the API endpoint and model at the top of `main.py`:

```python
url = "http://127.0.0.1:1234/v1/chat/completions"
model = "translategemma-4b-it"
```

Match these to your LM Studio / Ollama server.

### Usage

```bash
python main.py -i novel.txt -l "繁體中文"
```

| Argument | Description |
|---|---|
| `-i`, `--input_file` | Input text file (required) |
| `-c`, `--chunk_size` | Characters per chunk (default: 300) |
| `-l`, `--language` | Target language (default: 繁體中文) |
| `-r`, `--resume` | Resume from the saved status file |

### Output files

For an input `novel.txt`:

| File | Description |
|---|---|
| `novel-big5.txt` | Translated output (UTF-8) |
| `novel-translation-guide.json` | Generated glossary, style guide, and confirmed terms |
| `novel-translation-status.json` | Progress tracker used by `-r` |

### How it works

1. Sample several chunks and ask the LLM to identify the document type,
   writing style, and terminology.
2. Save the result as the translation guide.
3. Translate each chunk with the guide inserted into the prompt.
4. Extract newly discovered terms and append them to the guide.
5. On interruption, `-r` reloads the status file and continues.

### Example

```bash
python main.py -i novel.txt -l "繁體中文" -c 300
python main.py -i novel.txt -l "繁體中文" -r   # resume
```

## Part 2 — Downloaders and converters

### Kakuyomu novel downloader

Edit `work_id` in `downloaders/kakuyomu_jp_novel_downloader.py`, then run:

```bash
python downloaders/kakuyomu_jp_novel_downloader.py
```

Output: `novel_output.txt` in the current directory.

### Web novel downloader

```bash
python downloaders/web_context_download.py <base_url> <novel_num>
```

Example:

```bash
python downloaders/web_context_download.py https://example.com/novel/ 12345
```

Chapters are appended to `<novel_num>.txt`.

### EPUB to text

Put `.epub` files in the current directory and run:

```bash
python tools/epub2txt.py
```

Each `.epub` becomes a `.txt`.

### Simplified to Traditional Chinese

```bash
python tools/cn2big5.py input.txt output.txt
```

### Audit a translation JSON

`tools/audit.py` expects a JSON file with `original_text` and
`translated_text` lists:

```bash
python tools/audit.py pairs.json --out_file audit.txt --json_out_file audit.json
```

Optional: `--custom_language "Chinese"`.

The server URL is set near the top of `tools/audit.py` (default:
`http://127.0.0.1:5000/v1/chat/completions`, Text Generation WebUI style).
Edit it if your server uses a different port or API shape.

### Legacy

`legacy/all_json.py` batch-translates every `.txt` in the current directory,
but it imports the removed `Trans2Chinese` module. Use `main.py` instead.

## Part 3 — Video → SRT skill

### What it does

- faster-whisper with word-level timestamps
- tuned VAD (threshold 0.35, 600 ms silence, 300 ms padding)
- two passes: normal VAD pass + VAD-free gap retry for quiet/fast dialogue
- subtitle-sized cues (≤ 7 s, language-appropriate character limits)
- hallucination, repetition, prompt-leak, and boundary-duplicate cleanup
- UTF-8 + CRLF output (Windows Media Player compatible)
- verification and encoding-fix helpers

### Requirements

- Python 3.9+
- `ffmpeg` on `PATH` (or pass `--ffmpeg`)
- ASR dependencies:

```bash
pip install -r skills/video-to-srt/requirements.txt
```

- NVIDIA GPU is optional but strongly recommended.

### Using it in OpenCode

This repository includes `opencode.json`:

```json
{
  "skills": ["./skills"]
}
```

OpenCode discovers the `video-to-srt` skill automatically. For a global
install, copy the folder:

```text
skills/video-to-srt  ->  ~/.config/opencode/skills/video-to-srt
```

### Fast path

```bash
# 1. Transcribe
python skills/video-to-srt/scripts/transcribe_media.py INPUT.mkv --language ja

# 2. Clean loops / prompt leaks / boundary duplicates
python skills/video-to-srt/scripts/transcribe_media.py INPUT.mkv \
  --from-srt INPUT.srt --clean-only --suffix .clean

# 3. Recover missed speech
python skills/video-to-srt/scripts/transcribe_media.py INPUT.mkv \
  --from-srt INPUT.clean.srt --suffix .gapfill --gap-retry-min 8

# 4. Verify
python skills/video-to-srt/scripts/verify_srt.py INPUT.clean.gapfill.srt --expect-crlf
```

### Language recipes

| Language | Flags |
|---|---|
| Japanese | `--language ja --max-line-chars 24 --beam-size 10` |
| Cantonese | `--language yue --max-line-chars 22` |
| Chinese | `--language zh --max-line-chars 22` |
| English | `--language en --max-line-chars 42` |
| Korean | `--language ko --max-line-chars 28` |
| Auto | omit `--language`; check the detected language in the log |

Use `--beam-size 5` for speed and `--beam-size 10` for difficult audio.

### Output files

For `movie.mkv`:

| File | Description |
|---|---|
| `movie.srt` | Final subtitles (or `movie.<suffix>.srt`) |
| `movie.txt` | Timestamped plain-text transcript |
| `movie.words.json` | Optional word-level data (`--word-json`) |

### Fixing player issues

If a player shows raw block numbers/timestamps or mojibake, normalize the file:

```bash
python skills/video-to-srt/scripts/fix_srt_encoding.py movie.srt
```

The default is UTF-8 without BOM and CRLF. Add `--bom` if your player requires
a BOM.

### Translating the SRT

The skill creates the source-language SRT. To translate it:

- keep the block numbers and timestamps unchanged,
- translate only the text lines,
- for repeated lines/glossaries use a ledger-style workflow,
- for one-off jobs translate 50–100 cues in context,
- verify the result:

```bash
python skills/video-to-srt/scripts/verify_srt.py source.srt translated.srt --no-kana
```

## Troubleshooting

| Problem | Fix |
|---|---|
| Cues are 30–90 seconds long | Lower `--min-silence-ms` (default 600) |
| Quiet lines are missing | Run the gap-retry pass (`--gap-retry-min 8`) |
| Repeated text | Keep prompt/hotwords empty; run `--clean-only` |
| Prompt/hotword loops | Remove long prompts/hotword lists; clean the SRT |
| Player shows raw timestamps | `fix_srt_encoding.py` (CRLF) |
| Mojibake in player | `fix_srt_encoding.py --bom` |
| CUDA not available | Install CUDA libs or use `--device cpu` |
| LLM API errors | Check `url`/`model` in `main.py` and the server |

## License

MIT. See [LICENSE](LICENSE).
