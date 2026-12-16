# Experiments

Every change was measured with `eval/evaluate.py` before it was kept. Each run's full
report (per-question answers, retrieved chunks, model working, judge verdicts) is in
`eval/reports/`, named `<timestamp>_<question set>_<label>.json`.

**Setup for all runs:**
- Answer model `gemini-3.5-flash-lite` at temperature 0; embeddings `gemini-embedding-001`.
- 68 structure-aware chunks; `top_k = 6`; RRF k = 60.
- Test set `eval/test_set.json`: 23 questions in experiments 0–3, 25 from experiment 4 on (two guard questions added; see below).
- Score: the official 50 points (30 correct, 10 sources, 10 declines), always cross-checked as identical with the data pack's `score.py`.

## Summary

| # | Change | Score before | Score after | Decision |
|---|---|---|---|---|
| 0 | Baseline (hybrid search, first prompt) | – | 43.0 | – |
| 1 | Search mode: dense vs BM25 vs hybrid; `top_k` 1–6 | MRR 0.885 (dense) / 0.891 (BM25) | MRR 0.904 (hybrid) | **Keep hybrid, `top_k` 6** |
| 2 | Prompt: give rupee amounts and consequences | 43.0 | 44.7 | **Kept** |
| 3 | Retrieval: follow "see section N" cross-references | 44.7 | 48.0 | **Kept** |
| 4 | Decide `dont_know` before writing the answer; sharper prediction rule | 48.0 | 50.0 (50.0 on 25 questions) | **Kept** |
| – | Final setup, repeat run and sample questions | – | 50.0 and 50.0 | – |

Retrieval found the right page for every answerable question in every run, so experiments
2–4 target the answer step and the chunks around the right page.

---

## 0. Baseline

Report: `20261216-221549_test_set_baseline.json`

| Metric | Value |
|---|---|
| Official score | **43.0 / 50** (correct 25.0, sources 10.0, declines 8.0) |
| Answer / source / decline accuracy | 83.3% / 100% / 80% |
| Retrieval hit@6, recall@6, MRR | 100%, 100%, 0.917 |
| Judge: grounded / faithful / matches reference | 100% / 100% / 100% |

Failures:
- **T10, T12 (table + calculation):** the right refund row was found and T12 even worked out that 5 August is week 3, but the answer stopped at "50%" with no rupee amount.
- **T03:** correctly said "no", but left out that a student below 70% is detained.
- **T19 (prediction):** the reply said "we cannot predict", but `dont_know` was `false`.

**Noise:** an earlier run of the same setup, made before the judge was upgraded, scored 45.0, with T19 declined correctly. The model does not always set `dont_know` the same way, even at temperature 0, so differences of 1–2 points between single runs are within noise.

## 1. Search mode and `top_k`

**Hypothesis:** keyword search (BM25) handles clause numbers and exact amounts, and dense search handles paraphrases. Fusing them (RRF) should rank the right page higher than either alone.

**Method:** `python eval/evaluate.py --retrieval-only --mode {dense,bm25,hybrid}` on both the test set and the sample questions. This measures search alone, with no answer-model calls.

| Mode | MRR (test set, 18) | MRR (samples, 8) | MRR (all 26) | Right page ranked 1st |
|---|---|---|---|---|
| dense | 0.889 | 0.875 | 0.885 | 20/26 |
| bm25 | 0.870 | **0.938** | 0.891 | 21/26 |
| **hybrid** | **0.917** | 0.875 | **0.904** | 21/26 |

hit@6 and recall@6 were 100% for every mode on both sets.

- BM25 misses paraphrases: T01 and T05 (re-evaluation fee, counter application) rank 3.
- Dense misses the exact-code question T14 ("Explain clause 2.3") at rank 2.
- Hybrid is never worse than rank 2 and has the best MRR overall.

**`top_k`:** hybrid at `top_k` = 1, 2, 3, 4 and 6 all score hit@k 100%. The metric is saturated: three of the four documents are a single page, so any chunk of the fee policy counts as "the right page", and the newer-rule step adds the circular item on top of the top-k results. Page-level hit@k can catch a wrong document but cannot choose `top_k`.

**Decision:** keep hybrid. Keep `top_k = 6`, because multi-part questions need several chunks from the same page (T10 needs the refund table and the fee table; T16 needs clauses 6.4 and 11.2). Experiment 3 confirmed this limitation of the page-level metric.

## 2. Prompt: rupee amounts and consequences

**Hypothesis:** the model applies the right rule but stops at an intermediate result. Explicit rules should make it finish the calculation and state the consequence.

**Change** (`helpdesk/prompts.py`): two general rules, with no facts or answers.
- If a rule gives a percentage or rate for money paid or refunded, look up the amount it applies to and give the rupee figure.
- When the answer is "no", say what the sources say happens instead.

Report: `20261217-023808_test_set_exp2-amounts.json`

| | Before | After |
|---|---|---|
| Official score | 43.0 | **44.7** |
| Answer accuracy | 83.3% | 88.9% |
| Newer document wins | 4/5 | **5/5** (T03 now mentions detention) |
| Table + calculation | 0/2 | 0/2 |

**Why T10 and T12 still failed:** the reports list the chunks each answer received. The fee table, which holds "Tuition fee Rs 1,25,000", was **never retrieved** for these questions, so the model had no amount to multiply. Page-level retrieval metrics hid this, because the fee table is on the same page as the refund table.

**Decision:** keep it (+1.7, and T03 fixed). Fix the retrieval gap in experiment 3.

## 3. Follow "see section N" cross-references

**Hypothesis:** the documents link related parts themselves. The fee table's tuition row says "In part, see section 3" (the refund rules). Following that link, the same way circular "replaces clause X" links are followed, brings the amount and the rule together.

**Change:**
- `helpdesk/chunking.py` records the sections each chunk points to (`refers_to`).
- `helpdesk/retrieval.py` adds, after search, any chunk of the same document that refers to a retrieved chunk's section (reason `cross-reference`).
- The switch `config.FOLLOW_CROSS_REFERENCES` turns it on or off.

The only link in the pack is the fee table, which points to sections 3, 4 and 5.

Report: `20261217-024208_test_set_exp3-cross-references.json`

| | Before | After |
|---|---|---|
| Official score | 44.7 | **48.0** |
| Answer accuracy | 88.9% | **100%** (18/18) |
| Table + calculation | 0/2 | **2/2** (Rs 1,20,000 and Rs 62,500) |
| Judge matches reference | 94.4% | 100% |

**Decision:** keep it. The only remaining failure was T19, the decline flag.

## 4. Decide `dont_know` before writing the answer

**Hypothesis:** with `answer` generated before `dont_know`, the model writes a helpful explanation and then sets the flag to match what it wrote ("answered"). Two changes should fix this:
- deciding to decline first
- a sharper definition of a prediction

The risk is over-correcting: declining "Will I…" questions that the rules fully decide.

**Change:**
- `helpdesk/answer.py`: the structured-output field order is now `working → dont_know → answer → source_ids`.
- `helpdesk/prompts.py`:
  - A prediction is an outcome that depends on someone's decision or on a result not known yet.
  - If the rules alone decide it from facts the student gives, answer it.
  - A reply that says it cannot know or do something must set `dont_know`.

**Guarding against over-refusal:** two answerable "Will I…" questions were added to the test set before this run, making 25 questions.
- T24: "allowed to write the exam with 78% attendance?"
- T25: "First Class with CGPA 7.1?"

A spot check before the run:
- "Will my marks go up after re-evaluation?" and "Will my condonation be approved?" were declined.
- The 78%-attendance, 65%-detention and CGPA 7.1 questions were answered.

Report: `20261217-024619_test_set_exp4-decline-consistency.json`

| | Before (exp. 3, 23 questions) | After (23 original questions) | After (all 25) |
|---|---|---|---|
| Official score | 48.0 | **50.0** | **50.0** |
| Decline accuracy | 80% | 100% | 100% |
| False refusals | 0 | 0 | 0 (T24, T25 answered) |

One minor judge flag: T03 says "you will be detained", which comes from AC-07 item 3, while the answer cited item 2 on the same page. The cited page is correct, so the official source score is unaffected.

**Decision:** keep it.

## Final setup: repeatability and regression

| Run | Report | Score | Notes |
|---|---|---|---|
| Test set, repeat | `20261217-025035_test_set_final-repeat.json` | **50.0** | grounded 100%, faithful 100%, matches reference 100%; median 1.8 s |
| Sample questions | `20261217-024733_sample_questions_final.json` | **50.0** | no regression; judge 100% on all three checks |

**Last fix:** a fresh-clone test showed an answer saying "according to clause 4.3 in source S1", and "S1" is an internal label the student cannot see. The prompt now asks for documents and clauses by name or number, never by source id. Re-checked without the judge (`…_final-no-source-ids.json`): samples 50.0, test set 50.0, and no answer mentions a source id.

The final setup scored 50.0 on two separate test-set runs, and the T03 citation gap did not recur. Even so, the baseline's 43 vs 45 shows single runs can vary by a question or two, so these numbers are good evidence but not a guarantee on unseen questions.

## Lessons

1. **Measure search separately from answers.** Every failure after the baseline came from the answer step or from the chunks around the right page, not from finding the page.
2. **Page-level retrieval metrics are too coarse for a small corpus.** They showed 100% while the needed chunk was missing (experiment 2). The per-question reports, which list each retrieved chunk and the model's working, found the real cause.
3. **Use the documents' own structure.** "Replaces clause X" and "see section N" links, both parsed from the text, fixed the "newer document wins" and table + calculation cases without any hard-coded answers.
4. **The order of structured-output fields matters.** Asking for the decision before the prose made the decline flag agree with the answer.
5. **Add a guard test whenever a decline rule is tightened.** Without T24 and T25, a stricter prediction rule could have caused false refusals unnoticed.
