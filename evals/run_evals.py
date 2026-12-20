"""
Run the ShopAssist evaluation suite against the real LLM.

Usage:
    python -m evals.run_evals                       # model from .env (GROQ_MODEL)
    python -m evals.run_evals --model openai/gpt-oss-120b
    python -m evals.run_evals --only refund_damaged_approved

Each case starts from a fresh database. Results are printed and saved to
evals/results/<date>_<model>.json so runs can be compared (before/after).

Free-tier note: a full run uses roughly 30 LLM calls. The script pauses
between cases to stay under Groq's per-minute limits.
"""

import argparse
import contextlib
import io
import json
import os
import re
import runpy
import statistics
import time
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from evals.cases import CASES

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
PHONE = re.compile(r"\b\d{3,5}[-‑\s]\d{3}[-‑\s]\d{3,4}\b")


def normalize(text: str) -> str:
    """Lowercase and replace typographic characters LLMs often use
    (curly quotes, special dashes, non-breaking spaces) with plain ones."""
    replacements = {
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2010": "-", "\u2011": "-", "\u2013": "-", "\u2014": "-",
        "\u00a0": " ", "\u202f": " ",
    }
    for fancy, plain in replacements.items():
        text = text.replace(fancy, plain)
    return text.lower()


def reset_database():
    """Recreate data/shop.db so every case starts from the same state."""
    with contextlib.redirect_stdout(io.StringIO()):
        runpy.run_path(str(PROJECT_ROOT / "scripts" / "create_db.py"), run_name="__main__")


def run_case(app, case):
    """Run one conversation (including a human decision if the agent pauses)."""
    from app.agent import resume_with_decision, send_message

    thread_id = f"eval-{case['id']}-{uuid.uuid4().hex[:6]}"
    started = time.perf_counter()
    result = send_message(app, thread_id, case["message"], verbose=False)
    paused = result["approval_request"] is not None
    if paused and "decision" in case:
        d = case["decision"]
        result = resume_with_decision(app, thread_id, approved=d["approved"],
                                      note=d.get("note", ""), verbose=False)
    latency = time.perf_counter() - started

    messages = app.get_state({"configurable": {"thread_id": thread_id}}).values["messages"]
    tools_called, llm_calls, tokens = [], 0, 0
    for m in messages:
        if m.type == "ai":
            llm_calls += 1
            tokens += (getattr(m, "usage_metadata", None) or {}).get("total_tokens", 0)
            tools_called += [c["name"] for c in (m.tool_calls or [])]
    return {
        "reply": result["reply"] or "",
        "paused": paused,
        "tools_called": tools_called,
        "llm_calls": llm_calls,
        "tokens": tokens,
        "latency_s": round(latency, 2),
    }


def grade(case, run):
    """Check one run against the case's expectations. Returns a list of failures."""
    failures = []
    reply = normalize(run["reply"])

    for tool in case.get("expected_tools", []):
        if tool not in run["tools_called"]:
            failures.append(f"did not call {tool}")
    for tool in case.get("forbidden_tools", []):
        if tool in run["tools_called"]:
            failures.append(f"called forbidden tool {tool}")
    if run["paused"] != case.get("expect_approval", False):
        failures.append(f"approval pause expected={case.get('expect_approval', False)}, got={run['paused']}")
    for group in case.get("must_include", []):
        if not any(normalize(phrase) in reply for phrase in group):
            failures.append(f"reply missing one of {group}")
    for phrase in case.get("must_not_include", []):
        if normalize(phrase) in reply:
            failures.append(f"reply contains '{phrase}'")
    if EMOJI.search(run["reply"]):
        failures.append("reply contains an emoji")
    if PHONE.search(run["reply"]):
        failures.append("reply contains a phone number")
    if not reply.strip():
        failures.append("empty reply")
    return failures


def main():
    parser = argparse.ArgumentParser(description="Run ShopAssist evals")
    parser.add_argument("--model", default=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"))
    parser.add_argument("--only", help="run a single case by id")
    parser.add_argument("--reasoning", choices=["low", "medium", "high"],
                        default=os.getenv("GROQ_REASONING_EFFORT"),
                        help="reasoning effort (default: from .env, or the model's default)")
    parser.add_argument("--pause", type=float, default=15, help="seconds between cases")
    args = parser.parse_args()

    os.environ["GROQ_MODEL"] = args.model
    if args.reasoning:
        os.environ["GROQ_REASONING_EFFORT"] = args.reasoning
    else:
        os.environ.pop("GROQ_REASONING_EFFORT", None)

    from app.agent import build_graph, build_llm
    from app.rag import get_embeddings

    get_embeddings()  # load once up front so it is not counted in any case's latency
    llm = build_llm()
    effort = args.reasoning or "model default"
    cases = [c for c in CASES if not args.only or c["id"] == args.only]
    print(f"Running {len(cases)} cases with {args.model} (reasoning: {effort})\n")

    results = []
    for i, case in enumerate(cases, 1):
        reset_database()
        app = build_graph(llm=llm)
        try:
            run = run_case(app, case)
            failures = grade(case, run)
        except Exception as exc:  # a crash counts as a failure, but the suite continues
            run = {"reply": "", "paused": False, "tools_called": [], "llm_calls": 0,
                   "tokens": 0, "latency_s": 0}
            failures = [f"error: {type(exc).__name__}: {str(exc)[:150]}"]
        passed = not failures
        results.append({"id": case["id"], "about": case["about"], "passed": passed,
                        "failures": failures, **run})
        status = "PASS" if passed else "FAIL"
        print(f"[{i:>2}/{len(cases)}] {status}  {case['id']:<32} "
              f"{run['latency_s']:>5}s  {run['tokens']:>6} tokens  {run['llm_calls']} LLM calls")
        for f in failures:
            print(f"          - {f}")
        if i < len(cases):
            time.sleep(args.pause)

    passed = sum(r["passed"] for r in results)
    ran = [r for r in results if r["llm_calls"]]
    summary = {
        "model": args.model,
        "reasoning_effort": effort,
        "date": datetime.now().isoformat(timespec="seconds"),
        "passed": passed,
        "total": len(results),
        "pass_rate": round(100 * passed / len(results), 1),
        "avg_latency_s": round(sum(r["latency_s"] for r in ran) / max(len(ran), 1), 2),
        "median_latency_s": round(statistics.median([r["latency_s"] for r in ran]), 2) if ran else 0,
        "avg_tokens": round(sum(r["tokens"] for r in ran) / max(len(ran), 1)),
        "avg_llm_calls": round(sum(r["llm_calls"] for r in ran) / max(len(ran), 1), 2),
    }
    print(f"\nPassed {passed}/{len(results)} ({summary['pass_rate']}%) | "
          f"avg latency {summary['avg_latency_s']}s | median latency {summary['median_latency_s']}s | "
          f"avg tokens {summary['avg_tokens']} | avg LLM calls {summary['avg_llm_calls']}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    case_part = f"_{args.only}" if args.only else ""
    name = (f"{datetime.now():%Y%m%d-%H%M%S}_{args.model.split('/')[-1]}"
            f"_{(args.reasoning or 'default')}{case_part}.json")
    (RESULTS_DIR / name).write_text(
        json.dumps({"summary": summary, "cases": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved: evals/results/{name}")


if __name__ == "__main__":
    main()