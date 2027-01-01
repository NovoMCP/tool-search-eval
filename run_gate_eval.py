#!/usr/bin/env python3
"""Development eval for the engine's tool gate (NOVO_TOOL_GATE).

Runs every case through tool_search.search() with the gate off, then several
times with it on, because a model's answers can vary between calls. Scores both with a stricter rule than run_eval_local.py: a no-tool case
passes only if nothing outside the engine's always-included whitelist comes
back. Every case here has been seen, so these are development numbers and must
not be reported as held-out results.

Prints case ids, never the messages, so logs are safe to publish.

  ANTHROPIC_API_KEY=... EMBEDDING_PROVIDER=cohere COHERE_API_KEY=... \
      python run_gate_eval.py
"""
import argparse
import asyncio
import datetime
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

SRC = Path(os.environ.get("NOVOMCP_SRC", str(Path.home() / "dev/novomcp/orchestrator/src")))
sys.path.insert(0, str(SRC))
import yaml
from novomcp.mcp import tool_search as ts

TOP_K = 10
CONCURRENCY = 4
SECONDS_BETWEEN_STARTS = 0.2  # stays under typical provider rate limits
MAX_NOT_RUN = 0.02  # above this share, the result doesn't describe the gate


def load_cases(paths):
    cases = []
    for path in paths:
        for case in yaml.safe_load(open(path))["cases"]:
            cases.append({**case, "file": Path(path).name})
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        sys.exit("duplicate case ids")
    known = {t.name for t in ts.get_index().tools}
    unknown = {(c["id"], n) for c in cases for n in c.get("expected") or [] if n not in known}
    if unknown:
        sys.exit(f"cases expect tools that are not in the catalog: {sorted(unknown)}")
    return cases


def cache_query_embeddings():
    """Embed each message once, so every pass ranks identical vectors."""
    embed, cache = ts._embed_query, {}

    async def cached(query):
        if query not in cache:
            vector = await embed(query)
            if vector is None:
                return None
            cache[query] = vector
        return cache[query]

    ts._embed_query = cached


async def run(cases, gate):
    os.environ["NOVO_TOOL_GATE"] = "on" if gate else "off"
    limit = asyncio.Semaphore(CONCURRENCY)

    async def one(i, case):
        await asyncio.sleep(i * SECONDS_BETWEEN_STARTS if gate else 0)
        async with limit:
            result = await ts.search(case["query"], top_k=TOP_K)
        names = {t["name"] for t in result["tools"]}
        expected = set(case.get("expected") or [])
        meta = result["_meta"]
        g = meta.get("gate", {})
        return {
            "id": case["id"], "file": case["file"], "category": case["category"],
            "expected": len(expected), "found": len(expected & names),
            "missing": sorted(expected - names),
            "extra": len(names - ts.CORE_WHITELIST),
            "blocked": g.get("label") in ("question", "out_of_scope"),
            "mode": meta["mode"], "gate": g,
        }

    return await asyncio.gather(*(one(i, c) for i, c in enumerate(cases)))


def summarize(rows):
    real = [r for r in rows if r["expected"]]
    none = [r for r in rows if not r["expected"]]
    return {
        "expected_tools_found": [sum(r["found"] for r in real), sum(r["expected"] for r in real)],
        "no_tool_cases_passed": [sum(r["extra"] == 0 for r in none), len(none)],
        "real_requests_blocked": [sum(r["blocked"] for r in real), len(real)],
    }


def gate_cost(rows, price_in, price_out):
    gates = [r["gate"] for r in rows]
    ran = [g for g in gates if g.get("status") == "ran"]
    timed = sorted(g["duration_ms"] for g in gates if g.get("duration_ms") is not None)
    used = [g["tokens"] for g in gates if (g.get("tokens") or {}).get("input") is not None]
    out = {"ran": len(ran), "cases": len(gates), "not_run": {}}
    for g in gates:
        if g.get("status") != "ran":
            key = f"{g.get('status')}:{g.get('reason')}"
            out["not_run"][key] = out["not_run"].get(key, 0) + 1
    if timed:
        out["added_ms_median"] = round(statistics.median(timed))
        out["added_ms_p95"] = timed[min(len(timed) - 1, int(len(timed) * 0.95))]
    if used:
        tin = statistics.mean(t["input"] for t in used)
        tout = statistics.mean(t["output"] or 0 for t in used)
        out["mean_tokens"] = {"input": round(tin), "output": round(tout)}
        out["usd_per_1000_messages_uncached"] = round((tin * price_in + tout * price_out) / 1000, 4)
        read = statistics.mean(t.get("cache_read") or 0 for t in used)
        write = statistics.mean(t.get("cache_write") or 0 for t in used)
        # Anthropic's rates: reads cost 0.1x input, 5-minute writes 1.25x.
        billed = (tin - read - write) + 0.1 * read + 1.25 * write
        out["mean_cached_input_tokens"] = round(read)
        out["usd_per_1000_messages_this_run"] = round((billed * price_in + tout * price_out) / 1000, 4)
    if ran:
        out["provider"], out["model"] = ran[0].get("provider"), ran[0].get("model")
    return out


def embedding_info(index):
    """Name the embedding model, using the engine's own selection order."""
    if index.embedding_fallback:
        return None
    provider = (os.getenv("EMBEDDING_PROVIDER") or "").lower()
    if not provider:
        provider = ("openai" if os.getenv("OPENAI_API_KEY")
                    else "azure" if os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT")
                    else "cohere")
    variable, default = {
        "openai": ("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large"),
        "azure": ("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large"),
        "cohere": ("COHERE_EMBED_MODEL", "embed-english-v3.0"),
    }[provider]
    return {"provider": provider, "model": os.getenv(variable, default),
            "dimensions": int(index.embeddings.shape[1])}


def engine_commit():
    try:
        return subprocess.check_output(
            ["git", "-C", str(SRC), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


async def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*", default=["eval-set.yaml", "gate-dev-cases.yaml"])
    ap.add_argument("--price-in", type=float, default=0.10, help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=0.50, help="USD per 1M output tokens")
    ap.add_argument("--repeats", type=int, default=3, help="passes with the gate on")
    ap.add_argument("--out", help="write the full result as JSON")
    ap.add_argument("--allow-no-gate", action="store_true",
                    help="don't fail when the gate never ran (offline check)")
    args = ap.parse_args()

    await ts.build_index()
    index = ts.get_index()
    cases = load_cases(args.files)
    cache_query_embeddings()
    off = await run(cases, gate=False)
    modes = sorted({r["mode"] for r in off})
    if len(modes) > 1:
        sys.exit(f"query embedding failed for some cases, so results would mix modes: {modes}")
    passes = [await run(cases, gate=True) for _ in range(args.repeats)]
    on = [r for p in passes for r in p]
    gate = gate_cost(on, args.price_in, args.price_out)

    report = {
        "kind": "development, not held out",
        "date": datetime.date.today().isoformat(),
        "engine_commit": engine_commit(),
        "catalog_tools": index.size,
        "search_modes": modes,
        "gate_on_passes": args.repeats,
        "embedding": embedding_info(index),
        "prices_usd_per_million": {"input": args.price_in, "output": args.price_out},
        "gate": gate,
        "overall": {"gate_off": summarize(off), "gate_on": [summarize(p) for p in passes]},
        "by_file": {
            f: {"gate_off": summarize([r for r in off if r["file"] == f]),
                "gate_on": [summarize([r for r in p if r["file"] == f]) for p in passes]}
            for f in sorted({c["file"] for c in cases})
        },
    }
    print(json.dumps(report, indent=2))

    def show(title, keep, detail):
        print(title)
        hits = {}
        for r in on:
            if keep(r):
                hits.setdefault(r["id"], []).append(detail(r))
        for case_id, details in hits.items():
            print(f"  {case_id} ({len(details)}/{args.repeats} passes): {', '.join(sorted(set(details)))}")

    outcome = lambda r: r["gate"].get("label") or r["gate"].get("reason") or "?"
    show("\nReal requests blocked:", lambda r: r["expected"] and r["blocked"], outcome)
    show("No-tool cases that still returned tools:", lambda r: not r["expected"] and r["extra"], outcome)
    show("Expected tools missed without being blocked:",
         lambda r: r["missing"] and not r["blocked"], lambda r: " ".join(r["missing"]))

    if args.out:
        Path(args.out).write_text(json.dumps({**report, "cases_gate_on": on}, indent=2) + "\n")
    if gate["cases"] - gate["ran"] > MAX_NOT_RUN * gate["cases"] and not args.allow_no_gate:
        sys.exit(f"\nINVALID: the gate ran on only {gate['ran']} of {gate['cases']} calls. "
                 f"Don't use these numbers. Not run: {gate['not_run']}")


if __name__ == "__main__":
    asyncio.run(main())
