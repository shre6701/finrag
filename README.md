<div align="center">

# finrag

**Ask questions about US company filings, and measure what each search step really adds.**

![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![58 tests passing](https://img.shields.io/badge/tests-58_passing-1f883d?logo=pytest&logoColor=white)

[Results](#results) · [How it works](#what-it-does) · [Run it](#run-it) · [Known issues](#known-issues)

</div>

Question answering over SEC 10-K annual filings, built as a retrieval-augmented generation (RAG) pipeline with Claude. It compares three pipeline designs on the same corpus and the same test questions to see what each added step actually buys.

The filings come straight from SEC EDGAR for five companies: Apple, Microsoft, Nvidia, JPMorgan and ExxonMobil. The pipelines run in one notebook, `rag_pipeline1.ipynb`. Fetching, section splitting and scoring are in tested Python files.

| | |
|---|---|
| **Data** | The latest 10-K filings of Apple, Microsoft, Nvidia, JPMorgan and ExxonMobil, from SEC EDGAR |
| **Test** | 50 questions with known answers, 5 of which the filings can't answer |
| **Best result** | 30 of 50 correct with hybrid search and reranking, against 9 of 50 for plain search. One run with NVIDIA's Nemotron model, not Claude |
| **Main finding** | Search is the weak part, not reading. No pipeline found the balance sheet totals |

## What it does

1. **Fetches the latest 10-K for each company** from the EDGAR submissions API, opens the main document SEC names for that filing (`primaryDocument`) and converts it to plain text. It stops with an error if the file isn't a real 10-K. This code is in `edgar.py`.
2. **Chunks the text two ways.**
   - Baseline: fixed 512-character chunks with no structure.
   - Enhanced: splits each filing into its 10-K sections (all the numbered items, plus the discussion and accounts when they are printed after Item 15), then cuts each section into 800-character chunks with 100 characters of overlap. Every chunk keeps its company ticker and section name. This code is in `sections.py`.
3. **Removes near-duplicate chunks** from the enhanced set (cosine similarity of 0.95 or more).
4. **Builds the indexes.** A FAISS index of `all-MiniLM-L6-v2` embeddings for each chunk set, plus a BM25 index over the enhanced chunks.
5. **Answers questions with three pipelines** and scores them side by side.

## The three pipelines

| Pipeline | Retrieval | Prompt |
|---|---|---|
| Baseline | Dense search only (FAISS, top 5) on fixed chunks | Plain "answer using the context" |
| Hybrid+Rerank | BM25 + FAISS merged with Reciprocal Rank Fusion (top 10), then a cross-encoder (`ms-marco-MiniLM-L-6-v2`) picks the best 5 | Grounded: answer only from context, cite `[TICKER]`, say "Not found in provided filings." if absent |
| Full Enhanced | Same as Hybrid+Rerank, but the search query is first expanded with HyDE (Claude writes a short hypothetical 10-K passage and that text joins the query) | Same grounded prompt |

Why hybrid: BM25 catches exact financial terms (Basel III, NIM, CUDA) that a small general embedding model tends to miss. The cross-encoder then removes keyword matches that aren't actually relevant.

## Results

Scored on 24 December 2026 with `nvidia/nemotron-3.5-super-vl-120b-a12b`, a free model hosted by NVIDIA. One run, 150 answers. These are not Claude's scores.

| Pipeline | Correct | Numbers | Text facts | Unanswerable | Search missed it | Had it, still not correct |
|---|---|---|---|---|---|---|
| Baseline | **9 of 50** | 1 of 35 | 4 of 10 | 4 of 5 | 31 | 9 |
| Hybrid+Rerank | **30 of 50** | 16 of 35 | 9 of 10 | 5 of 5 | 20 | 0 |
| Full Enhanced | **28 of 50** | 14 of 35 | 9 of 10 | 5 of 5 | 22 | 0 |

- **Search is the problem, not reading.** In the two better pipelines, the figure was missing from the retrieved text for every answerable question they got wrong.
- **Balance sheets are the clearest gap.** No pipeline got total assets or shareholders' equity right for any of the five companies.
- **HyDE did not help.** Two answers fewer is too small a gap from one run to call it worse, but it adds a model call to every question and gained nothing.
- **Baseline's 9 is probably too low.** Its plain prompt often skipped the `FINAL:` line the marker needs, so 13 answers could not be marked and count as not correct. If all 13 were right it would have 22, still below the other two. It also differs from them in prompt and chunk size, so the gap is not down to search alone.

## Scored test: 50 questions with known answers

This checks whether each answer is right. It is the last part of the notebook. The scores are in Results above.

| Questions | How they are checked |
|---|---|
| 35 numbers (revenue, net income, diluted EPS, income tax, operating cash flow, total assets, equity, for 5 companies) | Against the figure the company reported to the SEC for that exact filing. Money within 0.5%, EPS to the cent. Sign and scale must be right |
| 10 text facts (reporting segments, auditor) | All required names must be in the final answer |
| 5 the filings can't answer | Only "NOT FOUND" counts as right |

Each question ends in one of four results: correct, wrong, not found, or no final line. A separate column says whether the retrieved text contained the answer, so a search miss can be told apart from a reading mistake.

Before anything is scored, `evalset.py` checks that every answer is really in the filing text, and drops the question with a message if it isn't. I checked all 50 against the filings that were latest on 23 December 2026.

What it doesn't show: number questions test lookup, not reasoning. The API could answer them without a language model, which is exactly why it can be used to mark them.

To run it without opening the notebook:

```bash
python run_scored.py --check   # free: tests the search only, no model calls
python run_scored.py --quick   # 50 model calls: the Hybrid+Rerank pipeline
python run_scored.py           # 200 model calls: all three pipelines
```

It uses Claude by default. To use a free model hosted by NVIDIA instead, add `NVIDIA_API_KEY` to `.env` (from build.nvidia.com). It tries the models listed in `nvidia_llm.py` and uses the first one your account can call; set `NVIDIA_MODEL` to choose one yourself. Thinking is switched off for Nemotron models. The model name is saved with every answer, and two models are never mixed in one score.

It saves as it goes, so if it stops you can run the same command again. The table for this README is written to `scored_summary.md`.

## What the other metrics mean

The notebook also runs 8 open questions and reports simple proxy metrics. They do not show whether an answer is right:

- **P@5**: the share of the 5 retrieved chunks that come from the company the question is about. For questions that aren't about one company, it measures how many different companies appear instead.
- **Grounding**: counts `[TICKER]` citations in the answer (2 or more scores 1.0). The baseline prompt never asks for citations, so it scores 0 by design. This metric shows the prompt is followed, not that the answer is correct.
- **Completeness**: answer length in words divided by 80, capped at 1.0.

## Fixed bugs

- **The fetcher loaded the wrong file for every company.** SEC's filing index links to the main 10-K through its viewer (`/ix?doc=...`). The old code opened that link, got a page with almost no text, and moved on to the next long file. For Microsoft that was a 70,000-character exhibit. For the other four it was the full submission, with exhibits and data files included. `edgar.py` now opens the main document SEC names.
- **Section labels were wrong on 64% of the main-section text**, measured on the five real filings by comparing the old labels with the new ones (Apple 0%, Microsoft 20%, Nvidia 44%, JPMorgan 86%, ExxonMobil 86%). There were three causes:
  - Microsoft's text has stray spaces inside headings ("B USINESS"), so they were missed.
  - Mentions such as "Refer to Item 1A. Risk Factors" were read as headings.
  - JPMorgan and ExxonMobil print their discussion and accounts after Item 15, and Nvidia its accounts, so most of that text got the wrong label.

## Known issues

- **Section splitting was checked on seven filings from five companies.** JPMorgan's was checked on a converted text copy, because the original page was too large to load in my test setup. Others may use layouts it doesn't know. If a main section can't be found, the whole filing is kept as one "Full Document".
- **About 20,000 characters of ExxonMobil's introduction to its financial section** are labelled "Form Summary", because no numbered item covers them.
- **Amended filings are ignored.** The fetcher takes the newest `10-K`, not a `10-K/A`.
- **ExxonMobil has a new SEC number.** Its ticker now points to ExxonMobil Holdings Corporation. This project uses the old number (34088), which holds the latest 10-K. Later filings will probably appear under the new one.
- **Deduplication compares each chunk against every chunk kept so far**, so it slows down quickly if you add many companies. The five current filings give 6,376 baseline chunks and 3,979 section chunks before deduplication, 3,848 after.

## Run it

Requirements: Python 3.10+ and an Anthropic API key.

```bash
git clone https://github.com/shre6701/finrag
cd finrag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root (it is gitignored):

```
ANTHROPIC_API_KEY="sk-ant-..."
```

SEC asks every client to identify itself. Add this to `.env` too:

```
SEC_USER_AGENT="your-name your-email@example.com"
```

Run the tests (no network needed) with `python -m pytest tests`.

Then open `rag_pipeline1.ipynb` and run the cells in order. The run writes `evaluation_results.csv`, `ablation_summary.csv`, three charts (`ablation_metrics.png`, `latency_comparison.png`, `precision_by_type.png`) and `demo_log.md`, which compares baseline and Full Enhanced answers to three demo questions. All of these are gitignored.

## Settings

All in the configuration cell:

| Setting | Value |
|---|---|
| LLM | `claude-sonnet-5-6` (set `FINRAG_MODEL` to change it) |
| Embeddings | `all-MiniLM-L6-v2` (384 dimensions) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Baseline chunk size | 512 characters, 50 overlap |
| Enhanced chunk size | 800 characters, 100 overlap |
| Final top-k | 5 |
| Hybrid candidates | 10 |
| RRF constant | 60 |
| Dedup threshold | 0.95 cosine |

To add a company, put its ticker and SEC CIK number in `COMPANIES`.

## Next steps

- Run the notebook and the scored test on the corrected filings, publish the results, and report search misses and reading mistakes separately.
- Save the FAISS and BM25 indexes after the first build so later runs skip the embedding step.
- Move the rest of the notebook into a small Python package with tests.

## References

- Gao et al., 2022. *Precise Zero-Shot Dense Retrieval without Relevance Labels* (HyDE).
- Nogueira & Cho, 2019. *Passage Re-ranking with BERT*.
- Thakur et al., 2021. *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*.
- Cormack et al., 2009. *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*.
