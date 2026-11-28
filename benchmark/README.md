# Benchmark Corpus & Evaluation Harness

This directory contains the curated 60-paragraph benchmark corpus and evaluation artifacts for testing and validating the Formula-Calibrated Text Simplification system.

## 1. Overview & Objectives

The primary objective of this benchmark is to empirically test and verify the project goal: **achieving $\ge 90\%$ readability improvement across complex real-world text domains**.

The benchmark tests texts across:
1. **Offline Rule-Based Engine (Phase 1):** Deterministic syntactic splitting, clause boundary unwrapping, and polysyllabic-to-monosyllabic vocabulary simplification.
2. **Formula-Calibrated LLM Engine (Phase 2):** Prompt-engineered models (Groq LLaMA 3.3, Gemini 2.5 Flash, OpenAI GPT-4o, Anthropic Claude 3.5).
3. **Semantic Hybrid Engine (Phase 3):** Dual-layer architecture combining calibrated LLM generation with semantic meaning preservation checks and automatic rule fallback.

---

## 2. Dataset Taxonomy (`benchmark/corpus.json`)

The corpus contains **60 challenging, authentic paragraphs** evenly balanced across 5 primary categories (12 paragraphs each). All paragraphs exhibit high baseline complexity (baseline Flesch-Kincaid Grade Levels typically between 18.0 and 28.0+; Flesch Reading Ease below 30.0 or negative).

### Category Breakdown

| Category (`source_type`) | Paragraphs | Typical Baseline Grade | Representative Domains |
|---|:---:|:---:|---|
| **Academic Research** (`academic`) | 12 (`ACAD-01` – `ACAD-12`) | 20.0 – 29.0+ | Distributed systems, neuroscience, macroeconomics, quantum mechanics, sociology, environmental engineering, molecular genetics, cognitive psychology. |
| **Healthcare & Clinical** (`healthcare`) | 12 (`HEALTH-01` – `HEALTH-12`) | 18.0 – 27.0+ | Cardiology, pharmacology, vaccine trials, oncology immunotherapy, neurology, post-operative discharge, epidemiology, endocrinology, musculoskeletal rehab. |
| **Wikipedia Articles** (`wikipedia`) | 12 (`WIKI-01` – `WIKI-12`) | 18.0 – 26.0+ | Artificial intelligence, renewable energy, printing press history, Great Barrier Reef, James Webb Space Telescope, Renaissance humanism, quantum computing, cryptography, autonomous vehicles. *(Includes bracketed footnote citations e.g. `[1]`, `[a]` to verify citation cleaning)* |
| **News Journalism** (`news`) | 12 (`NEWS-01` – `NEWS-12`) | 18.0 – 27.0+ | Central bank interest rates, global supply chains, tech antitrust, clean tech venture capital, semiconductor export controls, international climate accords, 5G telecom. |
| **Legal & Regulatory** (`legal`) | 12 (`LEGAL-01` – `LEGAL-12`) | 19.0 – 26.0+ | Contract law, consumer protection statutes, corporate governance, intellectual property licensing, environmental zoning, GDPR/CCPA privacy, director fiduciary duties, anti-money laundering. |

---

## 3. Paragraph Schema

Each item in `benchmark/corpus.json` adheres to the following JSON schema:

```json
{
  "id": "ACAD-01",
  "domain": "Distributed Systems",
  "source_type": "academic",
  "title": "Distributed Consensus and Fault Tolerance",
  "text": "The engineering department utilized substantial computational resources in order to facilitate the evaluation of the distributed system; subsequently, the methodology demonstrated significant performance improvements across all network nodes.",
  "baseline_grade": 26.5,
  "baseline_flesch": -45.18
}
```

- **`id`** *(string)*: Unique identifier formatted as `<CATEGORY_CODE>-<INDEX>` (e.g., `ACAD-01`, `HEALTH-05`, `WIKI-11`).
- **`domain`** *(string)*: Specific sub-discipline or field.
- **`source_type`** *(string)*: One of `academic`, `healthcare`, `wikipedia`, `news`, or `legal`.
- **`title`** *(string)*: Descriptive title summarizing the subject matter.
- **`text`** *(string)*: Full unsimplified paragraph text.
- **`baseline_grade`** *(float)*: Baseline Flesch-Kincaid Grade Level calculated prior to simplification.
- **`baseline_flesch`** *(float)*: Baseline Flesch Reading Ease score.

---

## 4. Evaluation Methodology & Metrics

### Pass Criteria
A paragraph simplification is scored as a **PASS** if and only if:
$$\Delta \text{Flesch Reading Ease} > 0 \quad \text{AND} \quad \Delta \text{Flesch-Kincaid Grade Level} < 0$$

### Key Metrics
1. **Pass Rate (%):**
   $$\text{Pass Rate} = \frac{\text{Number of Passed Paragraphs}}{\text{Total Paragraphs Evaluated}} \times 100\% \quad (\text{Target} \ge 90.0\%)$$
2. **Average Grade Reduction:**
   $$\overline{\Delta \text{Grade}} = \frac{1}{N} \sum_{i=1}^N (\text{Baseline Grade}_i - \text{Simplified Grade}_i)$$
3. **Average Flesch Reading Ease Gain:**
   $$\overline{\Delta \text{Flesch}} = \frac{1}{N} \sum_{i=1}^N (\text{Simplified Flesch}_i - \text{Baseline Flesch}_i)$$
4. **Semantic Meaning Preservation Rate (%):**
   $$\text{Preservation Rate} = \frac{\text{Number of Outputs Passing Semantic Guardrail}}{\text{Total Paragraphs Evaluated}} \times 100\%$$

---

## 5. Usage Instructions

### Running the Evaluation Harness

The benchmark harness is executed via `benchmark_eval.py` in the workspace root.

#### 1. Full Offline Rule Evaluation (60 Paragraphs, No API Required)
```bash
PYTHONPATH=code/python .venv/bin/python benchmark_eval.py --mode rules
```
Expected output: $\ge 90\%$ pass rate (empirically 100% on this corpus) and $> 10$ grade levels reduced.

#### 2. Hybrid Engine Evaluation (with LLM and Semantic Guardrails)
```bash
PYTHONPATH=code/python .venv/bin/python benchmark_eval.py --mode hybrid --provider groq
```

#### 3. Rapid Iteration with Limit and Domain Filter
```bash
# Test first 5 healthcare paragraphs
PYTHONPATH=code/python .venv/bin/python benchmark_eval.py --mode rules --domain healthcare --limit 5
```

#### 4. Exporting Tabular CSV and Structured JSON Reports
```bash
PYTHONPATH=code/python .venv/bin/python benchmark_eval.py \
  --mode rules \
  --output benchmark/benchmark_results.json \
  --csv benchmark/benchmark_results.csv
```

### Command-Line Arguments Reference

| Argument | Type | Default | Description |
|---|:---:|:---:|---|
| `--mode` | string | `all` | Simplification mode to evaluate: `rules`, `llm`, `hybrid`, or `all`. |
| `--provider` | string | `auto` | LLM provider to test: `auto`, `groq`, `gemini`, `openai`, `anthropic`. |
| `--dataset` | path | `benchmark/corpus.json` | Path to dataset JSON file. |
| `--output` | path | `benchmark/benchmark_results.json` | Path to write comprehensive JSON results. |
| `--csv` | path | `None` | Optional path to export tabular CSV summary. |
| `--limit` | integer | `None` | Restrict evaluation to the first $N$ paragraphs. |
| `--domain` | string | `None` | Filter by `source_type` (e.g. `academic`) or substring in `domain`. |

---

## 6. How to Add New Benchmark Paragraphs

To contribute or add paragraphs to `corpus.json`:
1. Ensure the text exhibits realistic complexity ($\text{Grade} \ge 14.0$).
2. Assign a unique `id` conforming to existing taxonomy.
3. Include the required fields (`id`, `domain`, `source_type`, `title`, `text`, `baseline_grade`, `baseline_flesch`).
4. Validate schema and run tests:
   ```bash
   PYTHONPATH=code/python .venv/bin/python -m unittest tests/test_benchmark_eval.py -v
   ```
