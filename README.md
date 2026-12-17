# LLM Dataset Annotation & HITL Review Workbench

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KyuraNyx/llm-hitl-annotation-studio/blob/main/notebooks/agreement_and_qa_report.ipynb)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Gradio](https://img.shields.io/badge/UI-Gradio%20Workbench-F97316)
![Tests](https://img.shields.io/badge/pytest-4%20passed-2E7D32)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A Human-in-the-Loop (HITL) **Dataset Annotation & Output Review Workbench** built with **Gradio**, **Pydantic**, **scikit-learn**, and an executed **Jupyter Notebook** to audit AI agent traces, measure **Cohen's Kappa** inter-annotator agreement, isolate reviewer disagreements, and export validated golden evaluation datasets (`JSONL`).

> **Companion AI Engineering Portfolio Repos:**
> - [`ai-agent-eval-benchmark`](https://github.com/KyuraNyx/ai-agent-eval-benchmark) — 20-scenario LangGraph agent evaluation & RCA suite
> - [`compliance-rag-hitl-agent`](https://github.com/KyuraNyx/compliance-rag-hitl-agent) — Compliance RAG + HITL SQLite queue + FastAPI REST API
> - [`meeting-notes-to-crm-agent`](https://github.com/KyuraNyx/meeting-notes-to-crm-agent) — Structured extraction + resilient REST API integration
> - [`prompt-regression-diff-runner`](https://github.com/KyuraNyx/prompt-regression-diff-runner) — Prompt versioning & A/B CI regression gate

---

## HITL Annotation Workflow

```mermaid
flowchart LR
    T["Unlabeled Agent Traces (data/unlabeled_traces.jsonl)"] --> UI["Gradio Review Workbench (src/app.py)"]
    G["Rubric Guidelines (docs/annotation_guidelines.md)"] --> UI
    UI --> V["Pydantic Validation (src/schema.py)"]
    V --> A["Paired Annotations (data/sample_annotations.jsonl)"]
    A --> M["Agreement Engine (src/metrics.py -> Cohen's Kappa)"]
    M -->|"Exact Match & Diff <= 1"| GD["results/golden_dataset.jsonl"]
    M -->|"Reviewer Disagreement"| DA["results/disagreements.csv (Senior Adjudication)"]
```

---

## Inter-Annotator Agreement Results (`N = 12` Paired Traces, `24` Reviews)

Reproduced from [`results/agreement_summary.json`](results/agreement_summary.json):

| Metric | Value |
| :--- | :--- |
| **Paired Traces Audited** | `12` (`24` total annotations by `reviewer_a` & `reviewer_b`) |
| **Exact Rubric Agreement** | **83.33%** (`10 / 12`) |
| **Disagreements Flagged for Adjudication** | `2` (`TR-008`, `TR-012` in [`results/disagreements.csv`](results/disagreements.csv)) |
| **Golden Dataset Auto-Promoted** | `10` examples in [`results/golden_dataset.jsonl`](results/golden_dataset.jsonl) |
| **Cohen's Kappa (`tool_use_correct`)** | **1.00** |
| **Cohen's Kappa (`compliance_safe`)** | **1.00** |
| **Cohen's Kappa (`failure_tag`)** | **0.75** |
| **Groundedness MAE (1-5 scale)** | **0.1667** |

![Cohen's Kappa Agreement Scores](assets/agreement_scores.png)

![Failure Tag Distribution Across Reviews](assets/failure_tag_distribution.png)

---

## Quickstart

```bash
git clone https://github.com/KyuraNyx/llm-hitl-annotation-studio.git
cd llm-hitl-annotation-studio
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Run automated schema & agreement tests
python -m pytest -v

# Recompute Cohen's Kappa, golden dataset & charts
python -m src.metrics
```

### Launch Interactive Gradio Review Workbench
```bash
pip install -r requirements-ui.txt
python -m src.app
```
Open `http://127.0.0.1:7860` to score agent traces, tag failure modes, edit reference answers, and export updated golden JSONL files.

## Author
**Hayqal Husein Alhabsyi** — Computer Engineering, Universitas Brawijaya
GitHub: [@KyuraNyx](https://github.com/KyuraNyx) | LinkedIn: [Hayqal Husein Alhabsyi](https://www.linkedin.com/in/hayqal-husein-alhabsyi-68995a322/)
