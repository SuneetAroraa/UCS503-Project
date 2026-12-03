# Readable — Web Text Simplification & Accessibility Extension

**Readable** is a software engineering project (UCS503) comprising a Python readability simplification engine, a FastAPI REST backend, and a Manifest V3 Chrome extension designed to convert dense web prose into clear, accessible English with customizable typography and real-time text-to-speech.

---

## Architecture Overview

The system is organized into three layers:

1. **Simplification & Evaluation Engine (`code/python/`)**
   - **LLM Simplifier (`llm_simplifier.py`)**: Multi-provider client supporting Groq, Google Gemini, OpenAI, and Anthropic, with multi-paragraph packed JSON batching (`simplify_packed_batch_with_llm`), fast-tier model routing, and an in-memory LRU cache.
   - **Offline Rule Engine (`simplifier.py`, `lexicon.py`, `preprocessing.py`)**: Deterministic lexical substitution and syntactic clause-splitting baseline with zero external API dependencies.
   - **Hybrid Coordinator (`hybrid_engine.py`)**: Routes between `llm`, `hybrid` (LLM with meaning verification and rule fallback), and `rules` modes.
   - **Meaning & Readability Verification (`meaning_check.py`, `readability.py`, `evaluation.py`)**: Verifies numeric, percentage, currency, negation/sentiment polarity, and named-entity preservation; computes Flesch-Kincaid Grade Level, Flesch Reading Ease, SMOG Index, and word-modification ratios.

2. **REST API (`code/python/api.py`)**
   - `GET /health`: Service health and active provider status.
   - `POST /simplify`: Single-passage simplification with readability deltas.
   - `POST /simplify/batch`: Concurrent and packed batch simplification for web pages, preserving inline DOM placeholder tokens (`[[R1X]]`) when meaning-safe mode is active.
   - `GET /benchmark/summary`: Exposes benchmark evaluation results from `benchmark/`.

3. **Chrome Extension (`chrome-extension/`)**
   - **Page Simplifier**: Viewport-first progressive batching (`2 -> 5` pipelined chunks) with three engine modes (`Full AI`, `Hybrid`, `Offline`) and three simplification levels (`Light`, `Standard`, `Ultra Easy`), plus one-click **Restore Original**.
   - **Page Appearance**: Live typography and color customization scoped strictly to simplified paragraphs, including a bundled offline **OpenDyslexic** font (`chrome-extension/fonts/`), font size, line spacing, text/background color pickers, and quick presets (`Default`, `Dyslexia Friendly`, `Warm Cream`, `Dark Mode`).
   - **Paste & Simplify**: In-popup scratchpad supporting manual paste or active-tab text selection.
   - **Text-to-Speech (Speech)**: Background playback via `chrome.tts` for simplified webpage paragraphs or pasted text, with voice selection and real-time speed adjustment (`0.5x`–`2.0x`) from the current playback offset.

---

## Repository Structure

```text
.
├── benchmark/                   # 60-paragraph evaluation corpus and baseline results
├── benchmark_eval.py            # Benchmark runner across academic, legal, medical, news, and Wikipedia prose
├── chrome-extension/            # Manifest V3 Chrome extension (popup, content script, background TTS, fonts, icons)
├── code/
│   └── python/                  # FastAPI server, hybrid/LLM/rule engines, readability, and meaning verification
├── docs/                        # MkDocs documentation source
├── journals/                    # Project development journals
├── project-proposal/            # Initial project proposal (LaTeX & PDF)
├── project-report-prototype-stage/ # Prototype-stage report (LaTeX & PDF)
├── project-report-final/        # Final project report (SE_Template_Report.pdf)
└── tests/                       # Unit, API, Chrome extraction, and end-to-end test suites
```

---

## Setup & Installation

### 1. Python Environment

Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install fastapi uvicorn pydantic spacy nltk textstat httpx python-dotenv google-genai
python -m spacy download en_core_web_sm
```

### 2. Environment Variables

Copy `.env.example` to `.env` and configure at least one LLM provider key (for example, Groq or Gemini):

```bash
cp .env.example .env
```

```ini
GROQ_API_KEY=your_groq_api_key_here
# Optional overrides:
# LLM_PROVIDER=groq
# GROQ_MODEL=llama-3.3-70b-versatile
```

### 3. Running the Backend Server

```bash
PYTHONPATH=code/python .venv/bin/uvicorn api:app --reload --port 8000
```

Verify the server is running:

```bash
curl http://127.0.0.1:8000/health
```

### 4. Loading the Chrome Extension

1. Open `chrome://extensions` in Google Chrome.
2. Enable **Developer mode** (top right).
3. Click **Load unpacked** and select the `chrome-extension/` directory.
4. Ensure the backend server is running on `http://127.0.0.1:8000` (for `Full AI` and `Hybrid` modes).

---

## Testing & Benchmarking

Run the unit, API, and Chrome extension test suites:

```bash
PYTHONPATH=code/python:. .venv/bin/python -m unittest discover -s tests -v
```

Run the end-to-end suite (including the live Groq test when `GROQ_API_KEY` is configured):

```bash
RUN_LIVE_GROQ_E2E=1 PYTHONPATH=code/python:. .venv/bin/python -m unittest tests/test_e2e_webpage_ai.py -v
```

Run JavaScript syntax checks across the Chrome extension:

```bash
for f in chrome-extension/*.js; do node --check "$f" || exit 1; done
```

Run the benchmark evaluation script:

```bash
PYTHONPATH=code/python .venv/bin/python benchmark_eval.py
```

---

## License

See [LICENSE](LICENSE) for license details.
