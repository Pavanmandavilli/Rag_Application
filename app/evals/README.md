# Document Q&A evaluations

Run from the repository root in a Python 3.11 environment. The optional requirements include the application dependencies. The API image does not need RAGAS.

```sh
python -m pip install -r app/evals/requirements.txt
python -m app.evals --check
python -m unittest discover -s tests -p "test_evals.py" -v
python -m app.evals --retrieval-only --output logs/evals-retrieval.json
python -m app.evals --output logs/evals-full.json
```

`--check` validates the JSONL file without connecting to PostgreSQL or loading a model. Both evaluation modes need the existing database and embedding model. Point the app's database settings at the indexed database. For a host process using Docker Compose, use localhost and the exposed PostgreSQL port. Upload the labeled PDFs through the existing API before running. The runner does not write to the database.

Retrieval-only mode calls the same retriever agent directly. It skips expected refusals and requires no LLM key. Full mode runs the router, retrieval, answer generation and checker with the usual settings, then judges the final answer using the configured LLM and embedding model. This sends questions, references, answers and supporting text to the configured provider and incurs additional model calls. Using the same model for generation and judging can bias scores.

## Dataset

Use `--dataset path/to/cases.jsonl` to select a file. [dataset.jsonl](dataset.jsonl) contains a small starter set for the 2023 Morgan Stanley Code of Conduct. Use the original upload filename and one-based PDF page positions, including cover pages. List all relevant pages. The runner matches filename and page exactly, so distinct documents with the same filename should be renamed before indexing.

```jsonl
{"question":"Which days is the library open?","reference":"Monday through Friday.","relevant_pages":[{"document":"guide.pdf","page":2}]}
{"question":"What is tomorrow's lunch menu?","expect_refusal":true}
```

## Reading the report

The default report is `logs/evals.json`. A new run overwrites the selected report. It contains questions, references, final answers, citation and chunk metadata, pipeline time in milliseconds excluding judging, and metric means with sample counts. Keep reports private. Failed cases and undefined metrics are reported separately and excluded from their respective averages. Partial failures or no scores produce a nonzero exit code.

| Metric | Interpretation |
| --- | --- |
| Precision@K and recall@K | Unique relevant pages found divided by K and by the total number of relevant pages, respectively. K comes from `TOP_K`. Missing ranks score zero. |
| MRR@K and hit rate@K | Mean reciprocal rank of the first relevant page and fraction of questions with at least one hit. Misses score zero. |
| nDCG@K | Binary relevance with logarithmic rank discount, normalized by ideal ordering. Duplicate pages occupy ranks but earn no extra credit. |
| Citation precision and recall | Overlap between final citations and labeled pages divided by the number of cited and relevant pages, respectively. No citations score zero. |
| Refusal accuracy and answer rate | Whether the final refusal decision matches the label across all cases, and the fraction of answerable cases that received an answer. |
| RAGAS faithfulness | Whether claims are supported by the same context the answer agent saw. |
| RAGAS answer relevancy and correctness | How closely the response addresses the question and agrees with the reference answer. |

Full mode scores retrieval and citations on answerable cases, including misses if routing bypasses retrieval. RAGAS scores only non-refused answers to answerable questions. Read its averages alongside answer rate and sample counts. The five starter cases are a smoke test. Expand the labeled set before comparing models or tuning thresholds.
