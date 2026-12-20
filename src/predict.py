"""Command-line inference tool for the Hate Speech Detection model.

Examples
--------
    python src/predict.py "Good morning, have a nice day!"
    python src/predict.py --threshold 0.4 "Some text to check"
    python src/predict.py --file data/processed/cleaned_dataset.csv --column tweet --limit 10
    python src/predict.py --batch-json examples.json --output results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from model_utils import HateSpeechDetector, summarize_result


def build_settings(args, defaults: dict | None = None) -> dict:
    settings = dict(defaults or {})
    if args.threshold is not None:
        settings["threshold"] = args.threshold
    if args.no_hate:
        settings["monitor_hate"] = False
    if args.no_offensive:
        settings["monitor_offensive"] = False
    return settings


def main(argv: list[str] | None = None) -> int:
    detector = HateSpeechDetector()
    parser = argparse.ArgumentParser(description="Detect hate speech / offensive language in text.")
    parser.add_argument("text", nargs="?", help="Text to analyse")
    parser.add_argument("--file", type=Path, help="CSV file of texts to analyse in batch")
    parser.add_argument("--column", default="tweet", help="Text column name for --file (default: tweet)")
    parser.add_argument("--limit", type=int, default=None, help="Maximum rows for --file")
    parser.add_argument("--output", type=Path, help="Write JSON results to this path")
    parser.add_argument("--json", action="store_true", help="Print results as JSON")
    default_threshold = detector.default_settings["threshold"]
    parser.add_argument(
        "--threshold", type=float, default=None,
        help=f"Alert threshold 0-1 (default {default_threshold:.2f}, the data-derived balanced preset)",
    )
    parser.add_argument("--no-hate", action="store_true", help="Do not flag hate speech")
    parser.add_argument("--no-offensive", action="store_true", help="Do not flag offensive language")
    args = parser.parse_args(argv)

    settings = build_settings(args, detector.default_settings)

    if args.file:
        df = pd.read_csv(args.file)
        if args.column not in df.columns:
            parser.error(f"Column '{args.column}' not found. Available: {list(df.columns)}")
        texts = df[args.column].astype(str).tolist()
        if args.limit:
            texts = texts[: args.limit]
        results = [r.to_dict() for r in detector.analyze_batch(texts, settings)]
        flagged = sum(1 for r in results if r["flagged"])
        summary = {
            "total": len(results),
            "flagged": flagged,
            "by_prediction": {
                label: sum(1 for r in results if r["predicted_label"] == label)
                for label in detector.labels
            },
            "results": results,
        }
        if args.output:
            args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"Wrote {len(results)} results to {args.output}")
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"Analysed {len(results)} texts | flagged: {flagged} | by prediction: {summary['by_prediction']}")
            for r in results[:10]:
                flag = "FLAGGED" if r["flagged"] else "ok"
                print(f"  [{flag:7}] {r['predicted_label']:18} | {r['text'][:90]}")
        return 0

    if not args.text:
        parser.error("Provide TEXT or --file CSV")
    result = detector.analyze(args.text, settings)
    if args.output:
        args.output.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(summarize_result(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
