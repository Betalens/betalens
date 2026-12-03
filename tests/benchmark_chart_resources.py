"""Read-only resource benchmark: .venv/bin/python tests/benchmark_chart_resources.py --db PATH --ids ID ID --samples 30."""
from __future__ import annotations

import argparse
import gzip
import json
import time

import numpy as np
from betalens.analyst.chart_resources import FileSource, SourceRef, archive_summary, build_resource, encode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True)
    parser.add_argument("--ids", required=True, nargs="+")
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    results = []
    for identity in args.ids:
        timings = {"summary": [], "nav": []}
        sizes = {}
        for _ in range(args.samples):
            started = time.perf_counter()
            source = FileSource(SourceRef("archive", args.db, identity))
            try:
                body = encode(archive_summary(source))
                timings["summary"].append((time.perf_counter() - started) * 1000)
                sizes["summary"] = len(body)
                started = time.perf_counter()
                nav = build_resource(source, "nav")
                body = encode(nav)
                timings["nav"].append((time.perf_counter() - started) * 1000)
                sizes.update(nav=len(body), navGzip=len(gzip.compress(body)), rawCount=nav["rawCount"])
            finally:
                source.close()
        results.append({"id": identity, "samples": args.samples, "ms": {
            key: {"p50": float(np.median(values)), "p95": float(np.percentile(values, 95))}
            for key, values in timings.items()}, "bytes": sizes})
    print(json.dumps({"conditions": "Local read-only archive, resource cache bypassed; OS page cache may be warm", "results": results}, indent=2))


if __name__ == "__main__":
    main()
