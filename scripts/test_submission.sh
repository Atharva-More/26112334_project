#!/usr/bin/env bash
# Test the submission ZIP the way an assessor would: unzip into a fresh folder, fresh virtual environment,
# pip install -r requirements.txt, run predict.py on a few images and validate every JSON.
#
#   bash scripts/test_submission.sh ../26112334.zip image1.jpg [image2.jpg ...]
set -euo pipefail
ZIP="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; shift
IMAGES=(); for f in "$@"; do IMAGES+=("$(cd "$(dirname "$f")" && pwd)/$(basename "$f")"); done
PY="${PYTHON:-python3.12}"
WORK="$(mktemp -d)"
echo "== unzip into $WORK"
cd "$WORK" && unzip -q "$ZIP"
PROJ="$(ls -d "$WORK"/*_project)"
cd "$PROJ"
echo "== fresh venv + pip install -r requirements.txt"
"$PY" -m venv .venv_test
source .venv_test/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
[ -f models/bubble_clf.joblib ] || echo "!! models/bubble_clf.joblib missing (download it from the README link)"
i=0
for img in "${IMAGES[@]}"; do
  i=$((i+1))
  python predict.py --input "$img" --output "out/pred_$i.json" --annotate "out/annot_$i.jpg" 2> "out_err_$i.txt" || { cat "out_err_$i.txt"; exit 1; }
  python - "out/pred_$i.json" <<'EOF'
import json, sys
sys.path.insert(0, ".")
from src.pipeline import validate_prediction
p = json.load(open(sys.argv[1]))
problems = validate_prediction(p)
n = sum(v is not None for v in p["answers"].values())
print(f"   {sys.argv[1]}: {'VALID' if not problems else problems}  student_number={p['student_number']}  answers={n}/120")
EOF
done
grep -h WARNING out_err_*.txt 2>/dev/null || true
echo "== OK: submission installs and runs from scratch ($PROJ)"
