#!/usr/bin/env python3
"""Prune stale JSONL trace files from a traces directory.

Trace files accumulate one per demo/run and are never committed, so
nothing cleans them up otherwise. Deletes `*.jsonl` files whose
modification time is older than `--keep-days` (default 30); other
files are left alone. `--dry-run` reports what would be pruned
without deleting anything. Exits 0 either way.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_ops.tracing import prune_traces


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="traces")
    parser.add_argument("--keep-days", type=float, default=30)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    pruned = prune_traces(args.dir, keep_days=args.keep_days, dry_run=args.dry_run)
    if args.dry_run:
        for path in pruned:
            print(f"would prune {path}")
    else:
        for path in pruned:
            print(f"pruned {path}")
    remaining = len(list(Path(args.dir).glob("*.jsonl"))) if Path(args.dir).exists() else 0
    print(f"pruned {len(pruned)} trace file(s); {remaining} remain in {args.dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
