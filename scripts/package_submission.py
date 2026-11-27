"""
Build the submission ZIP with the prescribed structure:  <student>.zip  ->  <student>_project/...

    python scripts/package_submission.py --student 26112334               # code + templates + model files
    python scripts/package_submission.py --student 26112334 --no-weights  # weights only via the Drive link

Included: README.md, requirements.txt, predict.py, evaluate.py, evaluate.ipynb, src/*.py, scripts/*.py,
models/README.md (+ model files), data/README.md, data/templates/ (needed at run time).
Excluded: datasets, outputs/, .venv/, caches, debug images.
"""
import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ["README.md", "requirements.txt", "predict.py", "evaluate.py", "evaluate.ipynb",
            "src/preprocessing.py", "src/registration.py", "src/mcq_detection.py", "src/text_recognition.py",
            "src/visualization.py", "src/pipeline.py", "models/README.md", "data/README.md"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--no-weights", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT.parent)
    args = ap.parse_args()

    files = list(REQUIRED)
    files += [str(p.relative_to(ROOT)) for p in sorted((ROOT / "src").glob("*.py")) if str(p.relative_to(ROOT)) not in files]
    files += [str(p.relative_to(ROOT)) for p in sorted((ROOT / "scripts").glob("*.py"))]
    files += [str(p.relative_to(ROOT)) for p in sorted((ROOT / "data" / "templates").glob("*"))
              if p.suffix in {".png", ".json"}]
    if not args.no_weights:
        files += ["models/bubble_clf.joblib", "models/bubble_thresholds.json"]

    missing = [f for f in files if not (ROOT / f).exists()]
    if missing:
        raise SystemExit(f"missing files: {missing}")
    assert any("s3231_0to9.png" in f for f in files) and any("s3231_0to8.json" in f for f in files), "templates missing"

    zpath = args.out / f"{args.student}.zip"
    top = f"{args.student}_project"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(ROOT / f, f"{top}/{f}")
    size = zpath.stat().st_size / 1e6
    print(f"wrote {zpath} ({size:.1f} MB, {len(files)} files)")
    for f in files:
        print("  ", f)


if __name__ == "__main__":
    main()
