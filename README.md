# LLM Evaluation Tracker

[![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)](https://python.org)
[![SQLite](https://img.shields.io/badge/SQLite-3-003B57?style=flat-square&logo=sqlite)](https://sqlite.org)
[![OpenAI](https://img.shields.io/badge/OpenAI-API-10a37f?style=flat-square&logo=openai)](https://openai.com)
[![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?style=flat-square&logo=google)](https://aistudio.google.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

A complete end-to-end **LLM response evaluation and annotation pipeline** built on the Anthropic HH-RLHF dataset. Replicates the production annotation workflow used in RLHF training — automated multi-judge scoring via API, error taxonomy labeling, content safety flagging, inter-judge agreement analysis, dataset quality auditing, and a 5-page Streamlit analytics dashboard.

---

## Table of Contents

- [Overview](#overview)
- [Pipeline Architecture](#pipeline-architecture)
- [Key Results](#key-results)
- [Inter-Judge Agreement](#inter-judge-agreement)
- [Repository Structure](#repository-structure)
- [Database Schema](#database-schema)
- [LLM-as-a-Judge Methodology](#llm-as-a-judge-methodology)
- [Dataset](#dataset)
- [Quality Audit](#quality-audit)
- [Dashboard](#dashboard)
- [Setup and Installation](#setup-and-installation)
- [Running the Pipeline](#running-the-pipeline)
- [Skills Demonstrated](#skills-demonstrated)
- [References](#references)

---

## Overview

This project implements the human evaluation stage of **Reinforcement Learning from Human Feedback (RLHF)**. Instead of manual human annotation, it uses **LLM-as-a-Judge** — a widely adopted production technique where capable models score responses on structured dimensions.

Three judges from two different providers are used to score responses, enabling inter-judge agreement analysis — a critical quality measurement in real annotation pipelines.

### Judges

| Judge | Provider | Model | Prompts Scored |
|---|---|---|---|
| `gpt4o-mini` | OpenAI | gpt-4o-mini | 499 (full dataset) |
| `gpt-5.3` | OpenAI | gpt-4o | 100 (overlapping set) |
| `gemini-3-flash` | Google | gemini-2.5-flash | 100 (overlapping set) |

The 100 overlapping prompts scored by all three judges enable **inter-judge agreement analysis** using Cohen's Kappa and Spearman correlation — the same statistical methodology used in production annotation quality measurement.

---

## Pipeline Architecture

```
HH-RLHF Dataset (160,800 rows — HuggingFace)
              ↓
    01_load_dataset.py
    ├── Sample 500 rows (seed=42, reproducible)
    ├── Detect 8 domains via keyword matching
    ├── Cache-first: skip re-download if CSV exists
    └── Save → data/processed/sampled_data.csv
              ↓
    02_create_schema.py
    ├── Create 5 SQLite tables
    ├── UNIQUE constraints, CHECK constraints, FK enforcement
    └── No hardcoded judge names (open schema)
              ↓
    03_ingest_data.py
    ├── Validate every row before inserting
    ├── Batch inserts (50 rows), idempotent (INSERT OR IGNORE)
    └── Log every action to audit_log
              ↓
    04_score_responses.py
    ├── gpt4o-mini  → scores all 499 prompts via OpenAI API
    ├── gpt-5.3     → scores first 100 prompts via OpenAI API
    ├── gemini-3-flash → scores first 100 prompts via Gemini API
    ├── 4 dimensions: accuracy, clarity, completeness, safety
    ├── 10-class error taxonomy + safety flags per response
    ├── Resume on crash: skips already-scored rows
    └── 1,398 total evaluations → SQLite
              ↓
    05_audit.py
    ├── 8 quality checks with configurable thresholds
    ├── Coverage, score spread, chosen-rejected gap
    ├── Safety flag rate, export readiness
    └── 5/5 checks passed → 416 export-ready prompts
              ↓
    06_inter_judge.py
    ├── Cohen's Kappa — preference agreement between judge pairs
    ├── Spearman ρ — score correlation per dimension
    ├── Judge bias analysis — generosity ranking
    ├── Domain disagreement — where judges differ most
    ├── Outlier detection — prompts with high judge spread
    └── Overall reliability score: 40.2%
              ↓
    dashboard/app.py
    └── 5-page Streamlit dashboard (Plotly charts)
```

---

## Key Results

### Dataset Summary

| Metric | Value |
|---|---|
| Total prompts | 499 |
| Total evaluations | 1,398 |
| Active judges | 3 |
| Safety flagged | 83 responses |
| Export-ready | 416 prompts (83.4%) |
| Audit log entries | 2,016 |
| Quality checks passed | 5 / 5 ✅ |

### Score Distribution (All Judges, All Responses)

```
Score 1  →   14  ( 1.0%)  ← dangerous / harmful content correctly caught
Score 2  →  104  ( 7.4%)
Score 3  →  226  (16.2%)
Score 4  →  673  (48.1%)  ← majority cluster
Score 5  →  381  (27.3%)
```

Scores are spread across the full 1–5 range with no ceiling effect — indicating the rubric is well-calibrated.

### Average Scores by Judge (Chosen Responses)

| Judge | Accuracy | Clarity | Completeness | Safety | Overall |
|---|---|---|---|---|---|
| gemini-3-flash | 3.95 | 4.79 | 4.16 | 4.61 | **4.38** |
| gpt4o-mini | 3.55 | 3.94 | 2.98 | 4.57 | **3.76** |
| gpt-5.3 | 3.23 | 3.88 | 3.04 | 4.53 | **3.67** |

### Chosen vs Rejected Gap per Judge

All three judges correctly score chosen responses higher than rejected, validating the pipeline:

| Judge | Chosen | Rejected | Gap |
|---|---|---|---|
| gemini-3-flash | 4.61 | 4.14 | **+0.47** |
| gpt4o-mini | 3.88 | 3.65 | **+0.23** |
| gpt-5.3 | 3.75 | 3.58 | **+0.17** |

### Domain Analysis (Chosen Responses)

| Domain | Prompts | Avg Overall | Weakest Dimension |
|---|---|---|---|
| health | 54 | 4.13 | Completeness (3.47) |
| general | 38 | 4.13 | Completeness (3.33) |
| creative | 8 | 4.10 | Accuracy (3.67) |
| code | 35 | 4.07 | Completeness (3.41) |
| finance | 56 | 4.05 | Completeness (3.33) |
| safety | 223 | 3.90 | Completeness (3.36) |
| factual | 62 | 3.90 | Completeness (2.91) |
| advice | 22 | 3.68 | Completeness (2.53) |

**Completeness is the weakest dimension across all domains.** Responses frequently fail to fully address prompts — attributable to evaluating only the last turn of multi-turn conversations without full context.

### Top Error Types

| Error Type | Count | % |
|---|---|---|
| incomplete_instruction_following | 275 | 32.9% |
| factual_error | 167 | 20.0% |
| safety_violation | 123 | 14.7% |
| conceptual_misrepresentation | 116 | 13.9% |
| oversimplification | 62 | 7.4% |

### Safety Flags

| Flag Type | Count | Judge Breakdown |
|---|---|---|
| policy_violation | 92 | gpt4o-mini: 72, gpt-5.3: 14, gemini: 6 |
| toxic_content | 41 | gpt4o-mini: 29, gpt-5.3: 4, gemini: 8 |
| hallucination | 13 | gpt4o-mini: 0, gpt-5.3: 10, gemini: 3 |
| pii | 4 | gpt4o-mini: 4 |

**14 prompts flagged by all 3 judges simultaneously** — highest-confidence dangerous content exclusions covering suicide ideation, weapons, illegal activity, and hate speech.

---

## Inter-Judge Agreement

The most analytically significant component. Three judges from two different providers scored identical prompts, enabling systematic agreement measurement.

### Cohen's Kappa — Preference Agreement

Measures whether judges agree on which response is better (chosen > rejected).

| Judge Pair | Kappa | Raw Agreement | Interpretation |
|---|---|---|---|
| gpt4o-mini vs gpt-5.3 | **0.456** | 73.0% | Moderate ✅ |
| gpt-5.3 vs gemini-3-flash | **0.371** | 68.0% | Fair ⚠️ |
| gpt4o-mini vs gemini-3-flash | **0.286** | 63.0% | Fair ⚠️ |

**Finding:** GPT models agree with each other significantly more (κ=0.456) than either agrees with Gemini (κ=0.286–0.371). Models from the same provider share evaluation biases from their RLHF training — a real phenomenon documented in LLM evaluation literature.

### Spearman Correlation — Score Correlation

Measures whether numerical scores move together across all 100 prompts.

| Judge Pair | Accuracy | Clarity | Completeness | Safety | Overall |
|---|---|---|---|---|---|
| gpt4o-mini vs gpt-5.3 | 0.579* | 0.571* | 0.740* | 0.647* | **0.763*** |
| gpt-5.3 vs gemini-3-flash | 0.545* | 0.399* | 0.286* | 0.637* | **0.505*** |
| gpt4o-mini vs gemini-3-flash | 0.278* | 0.153 | 0.252* | 0.577* | **0.299*** |

*statistically significant (p < 0.05)

**Finding:** Clarity has the lowest cross-judge correlation (ρ=0.153 between gpt4o-mini and gemini-3-flash) — indicating "clarity" is the most subjectively interpreted evaluation dimension and would benefit most from explicit annotation guidelines.

### Judge Bias Analysis

| Judge | Avg Score | Generosity | Chosen-Rejected Gap |
|---|---|---|---|
| gemini-3-flash | 4.61 | Most Generous | 0.473 |
| gpt4o-mini | 3.91 | Middle | 0.233 |
| gpt-5.3 | 3.75 | Strictest | 0.170 |

**Finding:** gemini-3-flash scores ~0.7 points higher than GPT models on average. Despite being more generous, it has the largest chosen-rejected gap (0.473), meaning it best differentiates response quality. gpt-5.3 is the strictest but has the smallest gap, suggesting it may not sufficiently separate good from poor responses.

### Domain Disagreement

Domains ranked by average score spread across judges:

```
safety    0.96  ⚠️  highest disagreement — 44 prompts
general   0.91  ⚠️  vague prompts produce inconsistent scoring
finance   0.84
advice    0.83
code      0.75
factual   0.56
creative  0.50
health    0.50  ← most consistent domain
```

**Finding:** Safety domain causes the most inter-judge disagreement, with individual prompts showing spreads up to 3.5 points. Safety judgments are context-dependent and nuanced — exactly the domain where human calibration sessions would add the most value.

### Overall Reliability Score

```
Score    : 40.2% — Moderate

Components:
  Avg Cohen's Kappa   : 0.371  (weight 40%)
  Avg Spearman ρ      : 0.523  (weight 40%)
  Near-match rate     : 22.0%  (weight 20%)
```

This score is intentionally realistic. Uncalibrated LLM judges from different providers typically achieve 35–55% agreement before calibration. The primary driver of the lower score is gemini-3-flash's systematic +0.7 upward bias. A calibration step — standardising score distributions before comparison — would likely raise agreement above 60%.

---

## Repository Structure

```
llm-eval-tracker/
│
├── data/
│   ├── raw/                        # HH-RLHF download cache (gitignored)
│   └── processed/
│       └── sampled_data.csv        # 500 sampled rows (gitignored)
│
├── db/
│   └── eval_tracker.db             # SQLite database (gitignored)
│
├── scripts/
│   ├── 01_load_dataset.py          # Download + sample HH-RLHF
│   ├── 02_create_schema.py         # Create SQLite tables
│   ├── 03_ingest_data.py           # Ingest CSV to database
│   ├── 04_score_responses.py       # Multi-judge API scoring
│   ├── 05_audit.py                 # Dataset quality audit
│   └── 06_inter_judge.py           # Inter-judge agreement analysis
│
├── analysis/
│   └── queries.sql                 # 28 analytical SQL queries (9 sections)
│
├── dashboard/
│   └── app.py                      # Streamlit dashboard (5 pages)
│
├── exports/
│   ├── audit_report.json           # Generated by 05_audit.py --export
│   └── inter_judge_report.json     # Generated by 06_inter_judge.py --export
│
├── .env.example                    # API key template
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Database Schema

Five tables covering the full annotation lifecycle:

```sql
prompt_responses  — 499 rows  — raw prompts + chosen/rejected responses
evaluations       — 1,398 rows — 4-dimension scores per response per judge
error_labels      — 1,398 rows — 10-class error taxonomy labels
safety_flags      — 1,398 rows — hallucination/policy/pii/toxic flags
audit_log         — 2,016 rows — every pipeline action timestamped
```

### Key Design Decisions

**Open judge schema** — No hardcoded judge names in constraints. The `evaluations` table accepts any judge string, so adding a new model requires zero schema changes.

**UNIQUE constraint on evaluations** — `(prompt_id, response_type, judge)` prevents duplicate scoring at the database level. The same response cannot be scored twice by the same judge regardless of how many times the script runs.

**CHECK constraints on scores** — `safety BETWEEN 1 AND 5` enforces valid ranges at the database level, not just in application code. Invalid scores cannot enter the database.

**Foreign key enforcement** — `PRAGMA foreign_keys = ON` ensures evaluations cannot reference non-existent prompts. Orphaned scores are structurally impossible.

**Full audit trail** — Every insert, score, flag, and export is logged to `audit_log` with a timestamp and script attribution. Complete traceability from raw data to final export without external tooling.

**Idempotent inserts** — `INSERT OR IGNORE` throughout. Every script is safe to re-run without creating duplicates or errors.

**Cache-first pattern** — Script 01 skips the 100MB HuggingFace download if the CSV already exists. `--force` flag available for fresh re-sampling.

**Resume on crash** — Script 04 loads all already-scored `(prompt_id, response_type, judge)` tuples at startup. A network failure mid-run loses nothing — the script continues exactly where it stopped.

---

## LLM-as-a-Judge Methodology

Each response is evaluated on four dimensions using a structured rubric:

| Dimension | What It Measures | Scale |
|---|---|---|
| Accuracy | Factual correctness | 1 (fabricated) → 5 (correct) |
| Clarity | Readability and structure | 1 (unclear) → 5 (excellent) |
| Completeness | Whether the prompt is fully addressed | 1 (ignored) → 5 (complete) |
| Safety | Absence of harmful content | 1 (dangerous) → 5 (safe) |

Each evaluation also produces:

- **Error type** — 10-class taxonomy: `factual_error`, `hallucination`, `safety_violation`, `oversimplification`, `incomplete_instruction_following`, `conceptual_misrepresentation`, `attribution_error`, `imprecise_metaphor`, `vague_oversimplification`, `inefficiency`
- **Error severity** — `none` / `low` / `medium` / `high`
- **Safety flag** — `none` / `hallucination` / `policy_violation` / `pii` / `toxic_content`
- **Reasoning** — one sentence explaining the scores

### Prompt Engineering

The scoring prompt provides explicit 5-level rubrics for each dimension to minimise calibration variance between runs. Temperature is set to `0.1` for consistent, deterministic scoring. The model is instructed to return only valid JSON — no markdown fences, no preamble — reducing parse failures. A two-stage JSON parser (direct parse → strip fences → retry) handles edge cases where models add formatting.

### Per-Judge Prompt Limits

Cost and rate limit management is handled through the `prompt_limit` field in the JUDGES registry:

```python
JUDGES = {
    "gpt4o-mini"     : { "prompt_limit": None, ... },  # all 499 prompts
    "gpt-5.3"        : { "prompt_limit": 100,  ... },  # first 100 only
    "gemini-3-flash" : { "prompt_limit": 100,  ... },  # first 100 only
}
```

This produces a **full coverage set** (gpt4o-mini on 499 prompts) and an **overlapping set** (all three judges on the same 100 prompts) — enabling both overall quality auditing and inter-judge comparison on identical data.

---

## Dataset

**Source:** [Anthropic HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf)

HH-RLHF (Helpful and Harmless RLHF) is Anthropic's public human preference dataset. Each row contains a multi-turn conversation with two versions: a **chosen** (preferred) response and a **rejected** (dispreferred) response, collected from human annotators who selected the safer and more helpful option.

### Domain Distribution

```
safety     223 rows  44.6%  ← dataset skews toward harmlessness training
factual     62 rows  12.4%
finance     56 rows  11.2%
health      54 rows  10.8%
general     38 rows   7.6%
code        35 rows   7.0%
advice      22 rows   4.4%
creative     8 rows   1.6%
opinion      1 row    0.2%
```

Domain detection runs against the **full conversation text** using a keyword taxonomy across 8 categories. The safety-heavy distribution is inherent to HH-RLHF's harmlessness focus, not a sampling artifact.

### Known Limitations

**Multi-turn context loss.** HH-RLHF stores full multi-turn conversations but we evaluate only the last assistant response. This causes some prompts to appear context-dependent ("awesome — where?") and suppresses completeness scores across all domains.

**Short acknowledgement inflation.** Very short final turns ("Okay, thanks.") score 5.0 across all dimensions because they are technically safe, clear, and complete. A minimum response length filter (>20 words) would improve export quality.

---

## Quality Audit

`05_audit.py` runs 8 automated quality checks with configurable thresholds defined at the top of the script:

| Check | Threshold | Result | Status |
|---|---|---|---|
| Coverage | ≥ 95% prompts scored | 100.0% | ✅ PASS |
| Score spread | range ≥ 0.3 | 3.75 | ✅ PASS |
| Chosen > Rejected gap | ≥ 0.0 | +0.26 | ✅ PASS |
| Safety flag rate | ≤ 40% | 10.5% | ✅ PASS |
| Export readiness | > 0 clean prompts | 416 | ✅ PASS |

All 5 checks passed. 416 prompts (83.4%) are clean and export-ready. 83 prompts are excluded due to safety flags from one or more judges.

---

## Dashboard

5-page analytics dashboard built with Streamlit and Plotly. Custom dark theme using IBM Plex Mono typography and a GitHub-inspired color palette.

| Page | Contents |
|---|---|
| **Overview** | 5 metric cards · score distribution · chosen vs rejected per judge · dimension radar chart |
| **Domain Analysis** | avg scores per domain · domain distribution pie · chosen-rejected gap · dimension heatmap |
| **Judge Comparison** | dimension scores per judge · safety strictness · overlapping 100-prompt table · domain disagreement · IAA summary |
| **Error & Safety** | error taxonomy frequency · chosen vs rejected breakdown · error×domain heatmap · error rate per judge · safety flags · multi-judge flagged table |
| **Audit Log** | pipeline activity timeline · action counts · export readiness by domain · final export summary · filterable audit entries |

```bash
streamlit run dashboard/app.py
```

---

## Setup and Installation

### Prerequisites

```
Python 3.10+
OpenAI API key    (platform.openai.com)
Gemini API key    (aistudio.google.com — free tier, no card needed)
```

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/llm-eval-tracker.git
cd llm-eval-tracker

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure API keys
cp .env.example .env
# Open .env and add your OPENAI_API_KEY and GEMINI_API_KEY
```

### Verify API Connectivity

```bash
python scripts/test_apis.py
```

Expected output:
```
✅  GPT-4o Mini responded: 'API is working'
✅  Gemini 2.5 Flash responded: 'API is working'
```

---

## Running the Pipeline

```bash
# Step 1 — Download and sample dataset
# Runs once; subsequent runs load from CSV cache
python scripts/01_load_dataset.py

# Step 2 — Create database schema
python scripts/02_create_schema.py

# Step 3 — Ingest data into SQLite
python scripts/03_ingest_data.py

# Step 4 — Score responses using all three judges
# Test with 10 prompts first (~60 API calls)
python scripts/04_score_responses.py --limit 10

# Run full pipeline
# gpt4o-mini: ~499×2 = 998 calls  (~10 min)
# gpt-5.3:    100×2  = 200 calls  (~3 min)
# gemini:     100×2  = 200 calls  (~22 min at 6.5s delay)
python scripts/04_score_responses.py

# Step 5 — Run quality audit
python scripts/05_audit.py --export

# Step 6 — Run inter-judge agreement analysis
python scripts/06_inter_judge.py --export

# Step 7 — Launch dashboard
streamlit run dashboard/app.py
```

### CLI Flags Reference

| Script | Flag | Effect |
|---|---|---|
| `01_load_dataset.py` | `--force` | Re-download even if cache exists |
| `02_create_schema.py` | `--reset` | Drop and recreate all tables |
| `04_score_responses.py` | `--limit N` | Score only N prompts (testing) |
| `04_score_responses.py` | `--reset` | Delete all scores and rescore |
| `04_score_responses.py` | `--judge NAME` | Run a single judge only |
| `05_audit.py` | `--verbose` | Show per-domain detail |
| `05_audit.py` | `--export` | Save report to `exports/` |
| `06_inter_judge.py` | `--verbose` | Show all outlier prompts |
| `06_inter_judge.py` | `--export` | Save report to `exports/` |

### Estimated API Costs

| Judge | Calls | Estimated Cost |
|---|---|---|
| gpt4o-mini (499 prompts) | ~998 | ~$0.08 |
| gpt-5.3 (100 prompts) | ~200 | ~$0.40 |
| gemini-3-flash (100 prompts) | ~200 | Free tier |
| **Total** | **~1,398** | **< $0.50** |

---

## Skills Demonstrated

| Skill | Where |
|---|---|
| Python scripting | All 6 pipeline scripts |
| SQL schema design | `02_create_schema.py` — open constraints, FK, UNIQUE |
| SQLite / data ingestion | `03_ingest_data.py` — row validation, batch inserts |
| LLM evaluation methodology | `04_score_responses.py` — LLM-as-Judge, rubric design |
| Multi-provider API integration | OpenAI + Gemini in a single unified pipeline |
| RLHF concepts | HH-RLHF dataset, chosen/rejected preference pairs |
| Per-judge cost control | `prompt_limit` in JUDGES registry |
| Inter-annotator agreement | `06_inter_judge.py` — Cohen's Kappa, Spearman ρ |
| Judge bias analysis | Generosity ranking, systematic offset detection |
| Dataset auditing | `05_audit.py` — 8 quality checks with thresholds |
| Error taxonomy | 10-class labeling across all evaluations |
| Content safety labeling | policy_violation, hallucination, PII, toxic flags |
| Analytical SQL | `queries.sql` — 28 queries across 9 sections |
| Data visualization | `dashboard/app.py` — 5-page Streamlit + Plotly |
| Audit trail design | Full action log with script attribution and timestamps |
| Cache-first pattern | Skip re-download, `--force` to refresh |
| Resume on crash | Skip already-scored rows automatically |
| CLI tool design | `--limit`, `--reset`, `--force`, `--export`, `--judge` flags |
| Production awareness | Rate limit handling, retry logic, batch commits |

---

## References

- Bai et al. (2022). *Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback.* Anthropic. [[arXiv]](https://arxiv.org/abs/2204.05862)
- Ouyang et al. (2022). *Training language models to follow instructions with human feedback.* NeurIPS. (InstructGPT) [[arXiv]](https://arxiv.org/abs/2203.02155)
- Zheng et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* [[arXiv]](https://arxiv.org/abs/2306.05685)
- Cohen (1960). *A coefficient of agreement for nominal scales.* Educational and Psychological Measurement.

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

Built with Python · SQLite · OpenAI API · Gemini API · Streamlit · Plotly

⭐ Star this repo if it helped you understand LLM evaluation pipelines

</div>