"""Benchmark script: 10 golden queries (5 precise, 5 vague) x 5 repeats with p50/p95 per stage."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from fastapi.testclient import TestClient

from legal_rag.api.main import create_app
from legal_rag.config import Settings
from legal_rag.indexing.embedder import clear_embed_memory_cache
from legal_rag.retrieval.query_rewrite import clear_rewrite_memory_cache

GOLDEN_QUERIES: List[Dict[str, Any]] = [
    # 5 precise legal queries
    {"kind": "precise", "query": "अंश चलन् र विवाह प्रमाण सम्बन्धी मुद्दामा प्रमाण ऐनको व्यवस्था के छ?", "filters": {"year_bs": "2081"}},
    {"kind": "precise", "query": "मुलुकी देवानी संहिता २०७४ दफा ६७ अनुसार विवाह प्रमाणित हुने आधार", "filters": None},
    {"kind": "precise", "query": "निजामती सेवा ऐन २०४९ दफा २१ र २२ बमोजिम बढुवा प्रक्रिया", "filters": None},
    {"kind": "precise", "query": "उत्प्रेषण र परमादेश रिट निवेदनमा अन्तरिम आदेश जारी हुने आधार", "filters": {"bench_type": "पूर्ण इजलास"}},
    {"kind": "precise", "query": "प्रमाण ऐन २०३१ दफा १० अनुसार सहमति कागजको कानूनी मान्यता", "filters": None},
    # 5 vague / lay queries
    {"kind": "vague", "query": "अंश र दोस्रो विवाह बारे अदालतको निर्णय", "filters": None},
    {"kind": "vague", "query": "कर्मचारी बढुवा रोकेको विरुद्ध के उपचार छ?", "filters": None},
    {"kind": "vague", "query": "बिरामी मान्छेलाई सहीछाप गराएको कागज मान्य हुन्छ कि हुँदैन?", "filters": None},
    {"kind": "vague", "query": "जागिरमा पदपूर्ति सूचनामा नाम छुटाए के गर्ने?", "filters": None},
    {"kind": "vague", "query": "अन्तरिम आदेश रोक्का गर्न के चाहिन्छ?", "filters": None},
]

STAGES = ["rewrite", "embed_query", "dense", "bm25", "rrf", "parent_context", "total", "http_ms"]


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return round(ordered[idx], 2)


def run_benchmark(
    rounds: int = 5,
    clear_caches: bool = False,
    out_md: Optional[Path] = None,
    title: str = "Benchmark Results",
) -> Dict[str, Any]:
    settings = Settings()
    if clear_caches:
        clear_rewrite_memory_cache()
        clear_embed_memory_cache()
        for p in (settings.query_rewrite_cache_path,):
            if p.exists():
                p.unlink()

    app = create_app(settings=settings)
    records_by_kind: Dict[str, Dict[str, List[float]]] = {
        "all": {s: [] for s in STAGES},
        "precise": {s: [] for s in STAGES},
        "vague": {s: [] for s in STAGES},
    }
    top3_snapshot: Dict[str, List[str]] = {}

    with TestClient(app) as client:
        for r_idx in range(rounds):
            for q_item in GOLDEN_QUERIES:
                payload: Dict[str, Any] = {
                    "query": q_item["query"],
                    "top_k": 5,
                    "use_hybrid": True,
                    "debug": True,
                }
                if q_item["filters"]:
                    payload["filters"] = q_item["filters"]

                t0 = time.perf_counter()
                resp = client.post("/api/v1/verdicts/search", json=payload)
                http_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                resp.raise_for_status()
                body = resp.json()

                timings = dict(body.get("timings_ms") or {})
                timings["http_ms"] = http_ms

                kind = q_item["kind"]
                for s in STAGES:
                    val = float(timings.get(s, 0.0))
                    records_by_kind["all"][s].append(val)
                    records_by_kind[kind][s].append(val)

                if r_idx == 0:
                    top3_snapshot[q_item["query"]] = [
                        f"{hit['citation']['doc_id']}:p{hit['citation']['paragraph_no']}"
                        for hit in body.get("results", [])[:3]
                    ]

    summary: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rounds": rounds,
        "queries": len(GOLDEN_QUERIES),
        "total_requests": rounds * len(GOLDEN_QUERIES),
        "metrics": {},
        "top3_snapshot": top3_snapshot,
    }

    lines = [
        f"# {title}",
        "",
        f"- **Generated:** {summary['generated_at']}",
        f"- **Workload:** {len(GOLDEN_QUERIES)} golden queries (5 precise, 5 vague) × {rounds} repeats = {rounds * len(GOLDEN_QUERIES)} requests",
        "",
    ]

    for group_name, label in (("all", "All Queries"), ("precise", "Precise Queries (5)"), ("vague", "Vague / Lay Queries (5)")):
        lines.append(f"## {label}")
        lines.append("")
        lines.append("| Stage | p50 (ms) | p95 (ms) | Mean (ms) |")
        lines.append("|---|---|---|---|")
        group_stats: Dict[str, Dict[str, float]] = {}
        for s in STAGES:
            vals = records_by_kind[group_name][s]
            p50 = percentile(vals, 50)
            p95 = percentile(vals, 95)
            mean_v = round(statistics.mean(vals), 2) if vals else 0.0
            group_stats[s] = {"p50": p50, "p95": p95, "mean": mean_v}
            lines.append(f"| `{s}` | {p50:.2f} | {p95:.2f} | {mean_v:.2f} |")
        summary["metrics"][group_name] = group_stats
        lines.append("")

    lines.append("## Top-3 Citation Snapshot")
    lines.append("")
    for q, hits in top3_snapshot.items():
        lines.append(f"- `{q}` → `{hits}`")

    md_text = "\n".join(lines) + "\n"
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_text, encoding="utf-8")

    print(md_text)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--clear-caches", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--title", type=str, default="Search Benchmark")
    args = parser.parse_args()
    run_benchmark(rounds=args.rounds, clear_caches=args.clear_caches, out_md=args.out, title=args.title)

