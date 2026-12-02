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
NGPU="$(nvidia-smi -L | grep -c GPU)"

# --- helpers for the C1/C2 stages -------------------------------------------------------------
task_data() {  # clones the public task repo OUTSIDE $WORK so task data never lands in the result zip
  ROOT="${DICO_ROOT:-${WORK%/}_task-repo}"
  if [ ! -d "$ROOT/final_data" ]; then
    git clone --depth 1 "${DICO_TASK_REPO:-https://github.com/ilopezgazpio/SemEval-2027-Task-X-DiCo-NLI}" "$ROOT"
  fi
}
par() {  # par <module> <args...>: one worker per GPU, jobs sharded i/NGPU; fails if any worker fails
  local mod="$1"; shift; local pids=() g rc=0
  for ((g = 0; g < NGPU; g++)); do
    CUDA_VISIBLE_DEVICES=$g PYTHONPATH=src python3 -m "$mod" "$@" --shard "$g/$NGPU" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  return $rc
}
finish() {  # exactly one zip in $OUT; $1 = suffix
  ( cd "$WORK" && zip -qr "$OUT/${STAGE}_s${SESSION}${1:-}.zip" . )
  ls -l "$OUT"
}
c1_install() { pip install -q -r requirements-c1.txt; }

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
  c1_smoke)
    # 2 optimizer steps of both arms on the real model (checks GPU, fp16, tokenizer, scorer). Not an experiment.
    cd "$(dirname "$0")"; c1_install; task_data
    for arm in plain anti; do
      PYTHONPATH=src python3 -m dico_nli.c1.run --smoke --arm "$arm" --lambdas 0.5 --root "$ROOT" --out "$WORK/c1_smoke" || { finish _FAILED; exit 5; }
    done
    PYTHONPATH=src python3 -m dico_nli.c1.run --mode aggregate --root "$ROOT" --out "$WORK/c1_smoke" --cycle C1smoke
    echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown} ngpu=$NGPU" > "$WORK/info.txt"
    ;;
  c1_encoder)
    # mDeBERTa-v3-base: arm B (plain + training-only consistency, lambda sweep on EN) and arm A (--arm anti, rule-1 gray zone, CV only).
    # Resume-safe: finished (arm, track, seed, fold) jobs in $WORK/c1 are skipped.
    cd "$(dirname "$0")"; c1_install; task_data
    C1="$WORK/c1"; RC=0
    par dico_nli.c1.run --arm plain --tracks 1 --root "$ROOT" --out "$C1" || RC=1                 # lambda sweep 0/0.1/0.5/1 on EN
    if [ $RC -eq 0 ]; then
      PYTHONPATH=src python3 -m dico_nli.c1.run --mode select-lambda --out "$C1" || RC=1
      BEST="$(cat "$C1/best_lambda.txt" 2>/dev/null || echo 0)"
      LAMS="0"; [ "$BEST" != "0" ] && LAMS="0 $BEST"
      par dico_nli.c1.run --arm plain --tracks 2 3 4 --lambdas $LAMS --root "$ROOT" --out "$C1" || RC=1
      par dico_nli.c1.run --arm anti --tracks 1 2 3 4 --root "$ROOT" --out "$C1" || RC=1
    fi
    PYTHONPATH=src python3 -m dico_nli.c1.run --mode aggregate --root "$ROOT" --out "$C1" || RC=1
    echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown} ngpu=$NGPU" > "$WORK/info.txt"
    if [ $RC -ne 0 ]; then finish _PARTIAL; echo "c1_encoder: failed jobs, partial results zipped" >&2; exit 6; fi
    ;;
  c2_llm_lora)
    # PREPARED, NOT RUN. Qwen2.5-7B-Instruct 4-bit + LoRA. Refuses to start unless C2_CONFIRM=1 (needs user approval first).
    [ "${C2_CONFIRM:-0}" = "1" ] || { echo "c2_llm_lora is prepared but not approved: set C2_CONFIRM=1" >&2; exit 7; }
    cd "$(dirname "$0")"; c1_install; task_data
    par dico_nli.c2_llm_lora --tracks 1 --root "$ROOT" --out "$WORK/c2" || { finish _PARTIAL; exit 6; }
    PYTHONPATH=src python3 -m dico_nli.c2_llm_lora --mode aggregate --root "$ROOT" --out "$WORK/c2"
    echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown} ngpu=$NGPU" > "$WORK/info.txt"
    ;;
  *)
    echo "unknown STAGE=$STAGE" >&2; exit 3 ;;
esac

finish
