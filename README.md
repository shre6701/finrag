# finrag

Question answering over SEC 10-K annual filings, built as a retrieval-augmented generation (RAG) pipeline with Claude. It compares three pipeline designs on the same corpus and the same test questions to see what each added step actually buys.

The filings come straight from SEC EDGAR for five companies: Apple, Microsoft, Nvidia, JPMorgan and ExxonMobil. Everything runs in one notebook, `rag_pipeline1.ipynb`.

## What it does

1. **Fetches the latest 10-K for each company** from the EDGAR submissions API, opens the main document SEC names for that filing (`primaryDocument`) and converts it to plain text. It stops with an error if the file isn't a real 10-K. This code is in `edgar.py`.
2. **Chunks the text two ways.**
   - Baseline: fixed 512-character chunks with no structure.
   - Enhanced: finds the standard 10-K sections (Business, Risk Factors, Legal, MD&A, Quantitative, Financials, Controls) with regex, then splits each section into 800-character chunks with 100 characters of overlap. Every chunk keeps its company ticker and section name.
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

The test set has 8 questions across 4 types: simple fact, deep context, multi-company, ambiguous, and edge cases whose answer is not in the filings. Averages from the run saved in the notebook. **This run used the old fetcher, which loaded the wrong files (see Known issues), so treat these numbers as out of date until the notebook is re-run:**

| Pipeline | P@5 | Grounding | Completeness | Avg latency |
|---|---|---|---|---|
| Baseline | 0.50 | 0.00 | 0.94 | 5.9 s |
| Hybrid+Rerank | 0.55 | 0.69 | 0.94 | 6.2 s |
| Full Enhanced | 0.55 | 0.75 | 0.92 | 12.1 s |

What the numbers say:

- **Hybrid+Rerank is the best trade-off.** It costs about 0.3 s more than the baseline and gets most of the grounding gain.
- **HyDE roughly doubles latency** (one extra Claude call per question) for a small gain in grounding and no gain in retrieval precision on this test set.
- **The retrieval gain is small** (0.50 to 0.55). Most of the improvement comes from the grounded prompt, not from better retrieval.

Corpus size for this run: about 80 million characters. Baseline chunking gave 183,589 chunks. Section-aware chunking gave 119,263, and deduplication cut that to 47,978.

## Scored test: 50 questions with known answers

The table above doesn't measure whether an answer is right. The last part of the notebook does. **It has not been run yet, so there are no scores here.**

| Questions | How they are checked |
|---|---|
| 35 numbers (revenue, net income, diluted EPS, income tax, operating cash flow, total assets, equity, for 5 companies) | Against the figure the company reported to the SEC for that exact filing. Money within 0.5%, EPS to the cent. Sign and scale must be right |
| 10 text facts (reporting segments, auditor) | All required names must be in the final answer |
| 5 the filings can't answer | Only "NOT FOUND" counts as right |

Each question ends in one of four results: correct, wrong, not found, or no final line. A separate column says whether the retrieved text contained the answer, so a search miss can be told apart from a reading mistake.

Before anything is scored, `evalset.py` checks that every answer is really in the filing text, and drops the question with a message if it isn't. I checked all 50 against the filings that were latest on 23 December 2026.

What it doesn't show: number questions test lookup, not reasoning. The API could answer them without a language model, which is exactly why it can be used to mark them.

Running it takes 150 answers plus 50 HyDE calls to Claude. To try one pipeline first: `run_scored({"Hybrid+Rerank": pipeline_hybrid_rerank})`.

## How the old scoring works (read before trusting the first table)

These are simple proxy metrics, not a full evaluation:

- **P@5**: the share of the 5 retrieved chunks that come from the company the question is about. For questions that aren't about one company, it measures how many different companies appear instead.
- **Grounding**: counts `[TICKER]` citations in the answer (2 or more scores 1.0). The baseline prompt never asks for citations, so its 0.00 is built in, not measured. This metric shows the prompt is followed, not that the answer is correct.
- **Completeness**: answer length in words divided by 80, capped at 1.0.

Each question has a short reference answer in the test set, but answers are not yet scored against it.

## Known issues

- **Fixed, results not yet re-run: the fetcher loaded the wrong file for every company.** SEC's filing index links to the main 10-K through its viewer (`/ix?doc=...`). The old code opened that link, got a page with almost no text, and moved on to the next long file. For Microsoft that was a 70,000-character exhibit (`msft-ex10_7.htm`), so every pipeline scored 0 precision on the Microsoft question. For the other four it was the full submission `.txt`, with exhibits and XBRL data included (JPMorgan alone was about 45 million characters). `edgar.py` now opens SEC's named main document. On Microsoft's 2025 filing that gives about 313,000 characters of the actual 10-K.
- **Section labels can still be wrong.** On Microsoft's real 10-K, the regex misses the Business and Risk Factors headings in the body and files that text under "Controls". The text is still indexed and searchable, but its section label is wrong.
- **Amended filings are ignored.** The fetcher takes the newest `10-K`, not a `10-K/A`.
- **ExxonMobil has a new SEC number.** Its ticker now points to ExxonMobil Holdings Corporation. This project uses the old number (34088), which holds the latest 10-K. Later filings will probably appear under the new one.
- **Indexing is slow on CPU.** In the saved run (on the oversized corpus), embedding the baseline chunks took about 3 h 18 min and the enhanced chunks about 48 min. Deduplication compares each chunk against every chunk kept so far, so it also grows quickly with corpus size.
- **8 test questions** is enough to compare pipelines roughly, not to claim one is better in general.

## Run it

Requirements: Python 3.10+ and an Anthropic API key. Expect several hours for the first run on a CPU.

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
| LLM | `claude-sonnet-5-6` (set `FINRAG_MODEL` to change it). The saved outputs used Sonnet 4, which was retired on 15 June 2026 |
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

- Re-run the notebook on the corrected filings and update the results table.
- Fix section detection so headings in the body are found, then test it on all five filings.
- Run the scored test, publish the results, and report search misses and reading mistakes separately.
- Save the FAISS and BM25 indexes after the first build so later runs skip the embedding step.
- Move the rest of the notebook into a small Python package with tests.

## References

- Gao et al., 2022. *Precise Zero-Shot Dense Retrieval without Relevance Labels* (HyDE).
- Nogueira & Cho, 2019. *Passage Re-ranking with BERT*.
- Thakur et al., 2021. *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*.
- Cormack et al., 2009. *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*.
