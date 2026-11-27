"""HITL Review Queue CLI: list | show <id> | resolve <id> --field ... --value ..."""

from __future__ import annotations

import argparse
import json
import sys

from legal_rag.logging_setup import setup_logging
from legal_rag.remediation.review_queue import (
    list_review_queue,
    resolve_review_item,
    show_review_item,
)


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    parser = argparse.ArgumentParser(
        prog="python -m legal_rag.remediation.review",
        description="Manage Human-in-the-Loop (HITL) validation review queue.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List queued documents awaiting human review")

    p_show = sub.add_parser("show", help="Show review items for a document")
    p_show.add_argument("doc_id", help="Document ID (e.g. nkp-ab12cd34ef56)")

    p_resolve = sub.add_parser("resolve", help="Patch a field, revalidate, and re-index")
    p_resolve.add_argument("doc_id", help="Document ID")
    p_resolve.add_argument("--field", required=True, help="Field name (e.g. decision_date_bs)")
    p_resolve.add_argument("--value", required=True, help="Corrected value")
    p_resolve.add_argument(
        "--no-reindex",
        action="store_true",
        help="Skip Qdrant/BM25 re-indexing after patching JSON",
    )

    args = parser.parse_args(argv)
    if args.cmd == "list":
        print(json.dumps(list_review_queue(), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "show":
        print(json.dumps(show_review_item(args.doc_id), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "resolve":
        res = resolve_review_item(
            doc_id=args.doc_id,
            field=args.field,
            value=args.value,
            rechunk_and_reindex=not args.no_reindex,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
