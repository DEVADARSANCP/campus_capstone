# NFIT Campus Help Desk

A terminal-based help desk for students of the Northfield Institute of Technology (NFIT).
It answers questions about the academic regulations, fees, refunds and examination rules
**only from the official documents**, cites the document and page behind every answer, and
says "I don't know" when the documents do not cover the question.

> NFIT is a fictional institute created for the GenAI Nexus Module 2 capstone.

> **Status:** work in progress.

## How it works

Every question goes through one function, `ask(question)` in `helpdesk/pipeline.py`, which returns:

```json
{"answer": "the reply, in plain words",
 "sources": [{"doc": "nfit_fee_and_refund_policy_2026-27.pdf", "page": 1}],
 "dont_know": false}
```

| Stage | What it does |
|---|---|
| Documents in | Extracts clean text from each PDF with its document name, page and date; chunks by clause and keeps tables whole |
| Search | Hybrid retrieval: Gemini embeddings + BM25 keyword search (handles bare clause numbers such as "9.3"), fused with Reciprocal Rank Fusion |
| Answers | Gemini writes a grounded answer with sources, applies the newer circular when documents disagree, and declines when it cannot know |
| Measuring | Own test set and evaluation script (`eval/`) |

## Setup

Requires Python 3.10 or newer and a free Gemini API key.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Create your `.env` from the template and add your key:

```bash
cp .env.example .env      # then edit .env: GEMINI_API_KEY=your_key
```

Unzip the data pack into `data/` (it is git-ignored and never committed):

```
data/
├── README.md
├── score.py
├── documents/   (4 PDFs)
└── questions/sample_questions.json
```

## Usage

Ask one question:

```bash
python ask.py "How much tuition fee do I get back if I withdraw in week 3?"
python ask.py                        # interactive mode; type 'exit' to quit
python ask.py --json "question"      # raw {answer, sources, dont_know} object
python ask.py --debug "question"     # also show retrieved chunks and the model's working
```

Answer a whole questions file and score it with the data pack's scorer:

```bash
python run_questions.py data/questions/sample_questions.json results.json
python data/score.py data/questions/sample_questions.json results.json
```

The first run embeds the documents once (a few seconds) and caches the vectors in `.cache/`.

Inspect the pipeline stages and run the tests:

```bash
python -m helpdesk.documents     # print the extracted text of every page
python -m helpdesk.chunking      # print every chunk and write .cache/chunks.json
python -m helpdesk.retrieval "what does clause 9.3 say?"   # ranked search hits
python -m pytest                 # run the test suite
```

## Evaluation

```bash
python eval/evaluate.py                     # own test set (eval/test_set.json), with LLM judge
python eval/evaluate.py --questions data/questions/sample_questions.json
python eval/evaluate.py --mode bm25 --label bm25-only --no-judge   # an experiment
python eval/evaluate.py --retrieval-only --mode dense             # search only, no answer calls
```

The report covers:
- the official 50-point score, cross-checked against `data/score.py`
- answer, source and decline accuracy, false refusals and missed declines
- retrieval hit@k, recall@k and MRR, measured before the model
- a Gemini judge for groundedness (hallucinations), faithfulness to citations, and agreement with the reference answer
- pass rate per hard case, and latency

Each run is saved to `eval/reports/`. Experiments are recorded in `eval/experiments.md`.

## Project structure

```
helpdesk/            source code (ask() lives in pipeline.py)
  config.py          paths, model names, retrieval settings
  llm.py             Gemini client with rate-limit retry
  documents.py       PDF -> ordered text and table blocks with doc/page/date
  chunking.py        clause-, item- and table-level chunks with replacement links
  embeddings.py      Gemini embeddings with an on-disk cache
  retrieval.py       hybrid search: embeddings + BM25 + clause lookup, fused with RRF
  prompts.py         answering rules given to the model (no facts or answers)
  answer.py          grounded answer with structured output and verified citations
  pipeline.py        ask(question): search -> answer -> {answer, sources, dont_know}
tests/               automated tests (python -m pytest)
ask.py               ask one question from the terminal
run_questions.py     answer a questions file and write a results file
eval/
  test_set.json      25 own questions with expected answers and sources
  evaluate.py        runs the test set and writes a report
  metrics.py         scoring functions (score.py rules, retrieval, declines)
  judge.py           Gemini judge: grounded / faithful / matches reference
  reports/           saved JSON report of every evaluation run
  experiments.md     every change tried, with before/after scores and the decision
```

## Scores

_To be filled in once the pipeline and evaluation are complete._
