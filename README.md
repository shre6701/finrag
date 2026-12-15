# finrag

Question answering over SEC 10-K annual filings, built as a retrieval-augmented generation (RAG) pipeline with Claude. It compares three pipeline designs on the same corpus and the same test questions to see what each added step actually buys.

The filings come straight from SEC EDGAR for five companies: Apple, Microsoft, Nvidia, JPMorgan and ExxonMobil. Everything runs in one notebook, `rag_pipeline1.ipynb`.

## What it does

1. **Fetches the latest 10-K for each company** from the EDGAR submissions API, reads the filing index, ranks the candidate documents and converts the best one to plain text.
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

The test set has 8 questions across 4 types: simple fact, deep context, multi-company, ambiguous, and edge cases whose answer is not in the filings. Averages from the run saved in the notebook:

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

## How the scoring works (read before trusting the table)

These are simple proxy metrics, not a full evaluation:

- **P@5**: the share of the 5 retrieved chunks that come from the company the question is about. For questions that aren't about one company, it measures how many different companies appear instead.
- **Grounding**: counts `[TICKER]` citations in the answer (2 or more scores 1.0). The baseline prompt never asks for citations, so its 0.00 is built in, not measured. This metric shows the prompt is followed, not that the answer is correct.
- **Completeness**: answer length in words divided by 80, capped at 1.0.

Each question has a short reference answer in the test set, but answers are not yet scored against it.

## Known issues

- **Microsoft's filing is wrong.** The fetcher picked an exhibit (`msft-ex10_7.htm`, about 70,000 characters) instead of the main 10-K, so section detection fell back to the whole document and every pipeline scores 0 precision on the Microsoft question. The fetcher keeps the longest document it has seen so far but stops early on anything over 50,000 characters, which is why the exhibit won.
- **The other four filings are full submission `.txt` files**, which include exhibits and XBRL data along with the 10-K body. This inflates the corpus (JPMorgan alone is about 45 million characters) and is likely why deduplication removed 60% of chunks.
- **Indexing is slow on CPU.** In the saved run, embedding the baseline chunks took about 3 h 18 min and the enhanced chunks about 48 min. Deduplication compares each chunk against every chunk kept so far, so it also grows quickly with corpus size.
- **8 test questions** is enough to compare pipelines roughly, not to claim one is better in general.
- `requirements.txt` lists `ragas`, `datasets`, `langchain-anthropic` and `tiktoken`, which the notebook doesn't use, and leaves out `python-dotenv`, which it does use.

## Run it

Requirements: Python 3.10+ and an Anthropic API key. Expect several hours for the first run on a CPU.

```bash
git clone https://github.com/shre6701/finrag
cd finrag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt python-dotenv jupyter
```

Create a `.env` file in the project root (it is gitignored):

```
ANTHROPIC_API_KEY="sk-ant-..."
```

SEC asks every client to identify itself. Change the `User-Agent` in `SEC_HEADERS` to your own name and email before fetching.

Then open `rag_pipeline1.ipynb` and run the cells in order. The run writes `evaluation_results.csv`, `ablation_summary.csv`, three charts (`ablation_metrics.png`, `latency_comparison.png`, `precision_by_type.png`) and `demo_log.md`, which compares baseline and Full Enhanced answers to three demo questions. All of these are gitignored.

## Settings

All in the configuration cell:

| Setting | Value |
|---|---|
| LLM | `claude-sonnet-4-0` |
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

- Fix the fetcher to pick the document whose type is exactly `10-K`, and drop exhibits and XBRL before chunking.
- Score answers against the reference answers (for example with RAGAS faithfulness and answer relevance) instead of counting citations.
- Save the FAISS and BM25 indexes after the first build so later runs skip the embedding step.
- Move the notebook code into a small Python package with tests.

## References

- Gao et al., 2022. *Precise Zero-Shot Dense Retrieval without Relevance Labels* (HyDE).
- Nogueira & Cho, 2019. *Passage Re-ranking with BERT*.
- Thakur et al., 2021. *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*.
- Cormack et al., 2009. *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*.
