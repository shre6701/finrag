"""Run the 50-question test without opening the notebook.

    python run_scored.py --check     free: builds everything and checks the search only, no model calls
    python run_scored.py --quick     50 model calls: the Hybrid+Rerank pipeline
    python run_scored.py             200 model calls: all three pipelines

With NVIDIA_API_KEY in .env it uses a free NVIDIA-hosted model. Otherwise it uses Claude and ANTHROPIC_API_KEY.

It uses the notebook's own code for the pipelines, so the two can't drift apart.
Answers are saved to scored_results.csv as they arrive. If it stops, run the same
command again and it carries on. Delete scored_results.csv to start from scratch.
The summary goes to scored_summary.md.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
RESULTS, SUMMARY = HERE / "scored_results.csv", HERE / "scored_summary.md"


class NoClaude:
    """Used by --check and by NVIDIA runs, so that nothing can call Claude."""
    def __getattr__(self, name):
        raise RuntimeError("expected here, because this run doesn't use Claude")


def load_notebook(use_claude: bool) -> dict:
    """Run the notebook's cells up to the pipeline definitions."""
    ns = {"__name__": "finrag_notebook"}
    for cell in json.loads((HERE / "rag_pipeline1.ipynb").read_text(encoding="utf-8"))["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or source.lstrip().startswith("%"):
            continue
        if not use_claude:
            source = source.split("# Quick smoke-test")[0]  # that part only tests the Claude key
        exec(compile(source, "rag_pipeline1.ipynb", "exec"), ns)
        if not use_claude and "client" in ns:
            ns["client"] = NoClaude()
        if "PIPELINES" in ns:
            return ns
    raise SystemExit("The notebook has no PIPELINES cell.")


def check_search(ns, questions, evalset):
    """How often the retrieved text holds the answer. HyDE needs Claude, so Full Enhanced is left out."""
    searches = {
        "Baseline": lambda q: ns["dense_retrieve"](q, ns["b_faiss"], ns["baseline_chunks"]),
        "Hybrid+Rerank": lambda q: ns["cross_rerank"](
            q, ns["hybrid_retrieve"](q, ns["e_faiss"], ns["e_bm25"], ns["enhanced_chunks"])),
    }
    answerable = [q for q in questions if q["evidence"]]
    print(f"\nAnswer was in the retrieved text (out of {len(answerable)}):")
    for name, search in searches.items():
        hits = sum(bool(evalset.answer_was_retrieved(
            q, [d.page_content for d in search(q["q"]) if d.metadata["ticker"] == q["ticker"]])) for q in answerable)
        print(f"  {name}: {hits}")
    print("\nThis is the search only, not a pass rate. No model calls were made.")


def last_nvidia_model() -> str:
    """Carry on with the model that gave the saved answers."""
    import pandas as pd
    if not RESULTS.exists():
        return ""
    names = [m for m in pd.read_csv(RESULTS).get("Model", pd.Series(dtype=str)).dropna() if "/" in m]
    return names[-1] if names else ""


def ask(pipelines, questions, evalset, pd, model):
    rows = pd.read_csv(RESULTS).to_dict("records") if RESULTS.exists() else []
    done = {(r["Pipeline"], r["Question"]) for r in rows if r.get("Model") == model}
    todo = [(name, q) for q in questions for name in pipelines if (name, q["q"]) not in done]
    print(f"\n{len(todo)} answers to get ({len(done)} already saved)")
    for n, (name, q) in enumerate(todo, 1):
        res = pipelines[name](q["q"], answer_format=evalset.FINAL_LINE)
        own = [d.page_content for d in res["docs"] if d.metadata["ticker"] == q["ticker"]]
        rows.append({"Model": model, "Pipeline": name, "Type": q["type"], "Ticker": q["ticker"], "Metric": q["metric"],
                     "Question": q["q"], "Expected": q["expected"], "Final": evalset.final_line(res["answer"]),
                     "Result": evalset.score(q, res["answer"]),
                     "Answer_retrieved": evalset.answer_was_retrieved(q, own),
                     "Latency_ms": round(res["latency_ms"]), "Answer": res["answer"]})
        pd.DataFrame(rows).to_csv(RESULTS, index=False)
        print(f"  {n}/{len(todo)} {name} | {q['ticker']} {q['metric']}: {rows[-1]['Result']}")
    df = pd.read_csv(RESULTS)
    return df[df["Model"] == model]  # never mix two models in one score


def summarise(df, total: int) -> str:
    lines = ["| Pipeline | Correct | Numbers | Text facts | Unanswerable | Search missed it | Had it, still not correct |",
             "|---|---|---|---|---|---|---|"]
    for name, g in df.groupby("Pipeline", sort=False):
        if len(g) < total:  # a half-finished pipeline would give a misleading score
            print(f"  left out of the summary: {name}, only {len(g)} of {total} answered")
            continue
        ok = g["Result"] == "correct"
        found = g["Answer_retrieved"].astype(str) == "True"
        answerable = g["Type"] != "unanswerable"
        cell = lambda kind: f"{int((ok & (g['Type'] == kind)).sum())} of {int((g['Type'] == kind).sum())}"
        lines.append(f"| {name} | **{int(ok.sum())} of {len(g)}** | {cell('number')} | {cell('text')} | {cell('unanswerable')} "
                     f"| {int((answerable & ~ok & ~found).sum())} | {int((answerable & ~ok & found).sum())} |")
    return "\n".join(lines) + "\n"


def why_no_connection(error: BaseException, base_url: str = "") -> str:
    """Plain reason for a failed connection. Never includes the key, which the raw error can contain."""
    while error.__cause__ or error.__context__:
        error = error.__cause__ or error.__context__
    name, text = type(error).__name__, str(error).lower()
    if "header value" in text:
        return "the key in .env has a character that isn't allowed. Copy it again, with nothing before or after it."
    if base_url:
        return ("ANTHROPIC_BASE_URL is set on this computer, so the script isn't calling Claude directly. "
                "In PowerShell run: Remove-Item Env:ANTHROPIC_BASE_URL")
    if "certificate" in text or "ssl" in text:
        return "something on this computer is checking secure traffic, usually antivirus, a VPN or a work or university network. Turn the VPN off or try a phone hotspot."
    if "getaddrinfo" in text or "name or service" in text or "name resolution" in text:
        return "this computer can't look up api.anthropic.com. Check the internet connection, VPN and DNS."
    if "refused" in text or "timed out" in text or "timeout" in name.lower() or "proxy" in text:
        return "a firewall, VPN or proxy is blocking api.anthropic.com. Turn the VPN off or try a phone hotspot."
    return f"unknown ({name}). Try a phone hotspot first."


def check_key():
    """Free, and fails now rather than after the slow part."""
    import anthropic
    try:
        anthropic.Anthropic().models.list(limit=1)
    except anthropic.AuthenticationError:
        raise SystemExit("Claude rejected the key in .env. Make a new one at console.anthropic.com.") from None
    except (anthropic.APIConnectionError, UnicodeEncodeError) as e:
        if isinstance(e, UnicodeEncodeError):
            raise SystemExit("The key in .env has a curly quote or other odd character. Use plain straight quotes.") from None
        raise SystemExit("Couldn't reach Claude: " + why_no_connection(e, os.environ.get("ANTHROPIC_BASE_URL", ""))) from None
    print("Claude key works.")


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--check", action="store_true", help="free: test the search only")
    args.add_argument("--quick", action="store_true", help="only the Hybrid+Rerank pipeline")
    args = args.parse_args()

    os.chdir(HERE)
    sys.stdout.reconfigure(encoding="utf-8")  # the notebook prints symbols that some Windows terminals can't
    sys.path.insert(0, str(HERE))
    from dotenv import load_dotenv
    load_dotenv(HERE / ".env", override=True)  # the key in .env wins over an old one saved in Windows
    # A stray space or line break in the key shows up as "Connection error", so remove them.
    os.environ["ANTHROPIC_API_KEY"] = "".join(os.environ.get("ANTHROPIC_API_KEY", "").split())
    if not os.environ.get("SEC_USER_AGENT"):
        raise SystemExit('Add SEC_USER_AGENT="your name your@email" to .env. The SEC blocks requests without it.')
    os.environ["NVIDIA_API_KEY"] = "".join(os.environ.get("NVIDIA_API_KEY", "").split())
    use_nvidia = bool(os.environ["NVIDIA_API_KEY"])
    if args.check or use_nvidia:
        os.environ["ANTHROPIC_API_KEY"] = "not-used"
    elif not os.environ["ANTHROPIC_API_KEY"]:
        raise SystemExit("Add NVIDIA_API_KEY (free) or ANTHROPIC_API_KEY to .env first. To test without a key, use --check.")
    if not args.check:
        if use_nvidia:
            import nvidia_llm
            print("Looking for a free NVIDIA model that works for your account...")
            print(f"NVIDIA key works. Model: {nvidia_llm.pick_model(first=last_nvidia_model())}")
        else:
            check_key()

    ns = load_notebook(use_claude=not (args.check or use_nvidia))
    if use_nvidia and not args.check:
        ns["_call_claude"] = nvidia_llm.call  # the pipelines look this name up when they run
    model = nvidia_llm.model_name() if use_nvidia and not args.check else ns["MODEL"]
    import pandas as pd
    import evalset
    from edgar import company_facts
    questions = evalset.build(ns["raw_docs"], {t: company_facts(cik) for t, cik in ns["COMPANIES"].items()})
    if args.check:
        return check_search(ns, questions, evalset)
    pipelines = {"Hybrid+Rerank": ns["PIPELINES"]["Hybrid+Rerank"]} if args.quick else ns["PIPELINES"]
    summary = f"Model: `{model}`\n\n" + summarise(ask(pipelines, questions, evalset, pd, model), len(questions))
    SUMMARY.write_text(summary, encoding="utf-8")
    print(f"\n{summary}\nSaved {RESULTS.name} and {SUMMARY.name}")


if __name__ == "__main__":
    main()
