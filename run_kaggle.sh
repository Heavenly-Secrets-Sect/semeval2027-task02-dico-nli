#!/usr/bin/env bash
# One Kaggle session. Contract: resume-safe, exactly one zip in $CI_OUTPUT_DIR, non-zero exit on failure.
# Launcher clones the repo into /kaggle/temp/repo; nothing is installed yet.
set -euo pipefail
SESSION="${1:?session}"
STAGE="${STAGE:-smoke}"
OUT="${CI_OUTPUT_DIR:-/kaggle/working}"
WORK="${CI_WORK_DIR:-/kaggle/temp/work}"
mkdir -p "$OUT" "$WORK"

nvidia-smi -L | grep -q GPU || { echo "no GPU" >&2; exit 2; }

case "$STAGE" in
  smoke)
    nvidia-smi > "$WORK/gpu.txt"
    echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown}" > "$WORK/info.txt"
    ;;
  baseline)
    # CPU baseline (grouped CV + official dev). Task data is not in this repo: clone the public task repo.
    cd "$(dirname "$0")"
    ROOT="${DICO_ROOT:-${WORK%/}_task-repo}"   # outside $WORK: task data must not land in the result zip
    if [ ! -d "$ROOT/final_data" ]; then
      git clone --depth 1 "${DICO_TASK_REPO:-https://github.com/ilopezgazpio/SemEval-2027-Task-X-DiCo-NLI}" "$ROOT"
    fi
    if [ ! -f "$WORK/baseline/summary.json" ]; then   # resume-safe: skip finished work
      PYTHONPATH=src python3 -m dico_nli.analysis.baseline --root "$ROOT" --out "$WORK/baseline" --cycle "${CYCLE:-C0}"
    fi
    test -f "$WORK/baseline/summary.json" || { echo "baseline produced no summary" >&2; exit 4; }
    echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown}" > "$WORK/info.txt"
    ;;
  *)
    echo "unknown STAGE=$STAGE" >&2; exit 3 ;;
esac

( cd "$WORK" && zip -qr "$OUT/${STAGE}_s${SESSION}.zip" . )
ls -l "$OUT"
