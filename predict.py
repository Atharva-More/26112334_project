"""
Read one completed S3231 answer sheet and write the prediction as JSON.

    python predict.py --input path/to/form.jpg --output path/to/prediction.json

Optional (never changes the JSON):
    --annotate out.jpg     save an annotated image of the recognised responses (Extension 2)
    --answer-key key.json  with --annotate: colour answers correct / incorrect / blank / ambiguous
    --verbose              print diagnostics (sheet type, registration quality, timing) to stderr

The JSON always contains every required field; anything that cannot be read reliably is null.
Predictions never depend on the answer key.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.pipeline import OMRPipeline, validate_prediction  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="S3231 answer-sheet reader")
    ap.add_argument("--input", required=True, help="image of a completed S3231 form")
    ap.add_argument("--output", required=True, help="where to write the prediction JSON")
    ap.add_argument("--annotate", help="optional path for an annotated image (Extension 2)")
    ap.add_argument("--answer-key", help="optional answer key JSON for the annotated image")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    pipe = OMRPipeline()
    pred, diag = pipe.process(args.input)
    problems = validate_prediction(pred)
    assert not problems, problems  # the pipeline guarantees the schema; fail loudly if that ever breaks

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(pred, indent=2))

    if args.annotate:
        try:
            from src.visualization import annotate
            key = json.loads(Path(args.answer_key).read_text()) if args.answer_key else None
            annotate(diag, pred, args.annotate, answer_key=key)
        except Exception as e:  # the annotated image is optional: never break the JSON output
            print(f"[annotate] skipped: {type(e).__name__}: {e}", file=sys.stderr)

    if args.verbose:
        info = {k: v for k, v in diag.items() if not k.startswith("_") and k not in ("raw", "trace")}
        print(json.dumps(info, indent=1, default=str), file=sys.stderr)


if __name__ == "__main__":
    main()
