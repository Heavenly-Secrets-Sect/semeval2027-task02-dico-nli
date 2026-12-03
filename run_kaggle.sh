#!/usr/bin/env bash
# One Kaggle session. Contract: resume-safe, exactly one zip in $CI_OUTPUT_DIR, non-zero exit on failure.
# Launcher clones the repo into /kaggle/temp/repo; nothing is installed yet.
set -euo pipefail
SESSION="${1:?session}"
STAGE="${STAGE:-smoke}"
OUT="${CI_OUTPUT_DIR:-/kaggle/working}"
WORK="${CI_WORK_DIR:-/kaggle/temp/work}"
mkdir -p "$OUT" "$WORK"
exec > >(tee -a "$WORK/session.log") 2>&1   # everything lands in the zip (also on failure)
ZIPPED=""
on_exit() {  # any non-zero exit without a zip yet -> zip the whole stage dir as <stage>_s<k>_FAILED.zip
  local rc=$?
  if [ $rc -ne 0 ] && [ -z "$ZIPPED" ]; then
    echo "EXIT rc=$rc: zipping $WORK as FAILED" >&2
    sleep 1  # let tee flush the last log lines
    ( cd "$WORK" && zip -qr "$OUT/${STAGE}_s${SESSION}_FAILED.zip" . ) || true
  fi
}
trap on_exit EXIT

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
  ZIPPED=1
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
  c1b_night)
    # C1b: encoder comparison, plain head only (rule-1 safe; the anti head is never run here). Session k -> models via configs/c1b_encoders.json:
    #   1 xlmr_large | 2 e5_large | 3 mdeberta (5-seed reference) + labse + berteus_eu (+ Mixed track). Seeds 42/123/2024/7/99, seed-major,
    #   resume-safe per (model, track, seed, fold) job; stops STARTING jobs BUDGET_HOURS-0.75h after the script began.
    START="$(date +%s)"; BUDGET_H="${BUDGET_HOURS:-10}"
    cd "$(dirname "$0")"; c1_install; task_data
    DEADLINE=$((START + $(python3 -c "print(int(($BUDGET_H - 0.75) * 3600))")))
    case "$SESSION" in ''|*[!0-9]*) echo "session must be an integer" >&2; exit 3 ;; esac
    MODELS="$(PYTHONPATH=src python3 -c "from dico_nli.c1b import models as m; print(' '.join(m.session_plan(m.load('configs/c1b_encoders.json'), $SESSION)['models']))")" || exit 3
    MIXED="$(PYTHONPATH=src python3 -c "from dico_nli.c1b import models as m; print(int(m.session_plan(m.load('configs/c1b_encoders.json'), $SESSION)['mixed']))")" || exit 3
    TR="1 2 3"; [ "$MIXED" = "1" ] && TR="1 2 3 4"
    C1B="$WORK/c1b"; RC=0
    echo "c1b_night session=$SESSION models=[$MODELS] tracks=[$TR] ngpu=$NGPU deadline_in_s=$((DEADLINE - START))"
    # smoke gate: 2 optimizer steps of the real model(s) at the real batch size; fails fast (minutes) on imports/paths/tokenization/format/memory
    for key in $MODELS; do
      PYTHONPATH=src python3 -m dico_nli.c1b.run --model-key "$key" --smoke --root "$ROOT" --out "$WORK/c1b_smoke" || { echo "SMOKE GATE FAILED for $key" >&2; exit 5; }
      if ! grep -q '"skip": true' "$WORK/c1b_smoke/$key/resolved_model.json" 2>/dev/null; then
        PYTHONPATH=src python3 -m dico_nli.c1b.check_smoke "$WORK/c1b_smoke/$key" || { echo "SMOKE OUTPUT CHECK FAILED for $key" >&2; exit 5; }
      fi
    done
    for key in $MODELS; do
      if [ "$(date +%s)" -ge "$DEADLINE" ]; then echo "deadline reached: not starting $key" >&2; continue; fi
      par dico_nli.c1b.run --model-key "$key" --tracks $TR --root "$ROOT" --out "$C1B" --deadline-epoch "$DEADLINE" || RC=1
    done
    RUNS=""
    for key in $MODELS; do
      [ -d "$C1B/$key/jobs" ] || continue
      PYTHONPATH=src python3 -m dico_nli.c1b.run --model-key "$key" --mode aggregate --root "$ROOT" --out "$C1B" || RC=1
      RUNS="$RUNS $key=$C1B/$key"
    done
    case " $RUNS " in *" mdeberta="*) PYTHONPATH=src python3 -m dico_nli.analysis.paired_dev --runs $RUNS --reference mdeberta --root "$ROOT" --out "$C1B/paired_session$SESSION.json" > "$C1B/paired_session$SESSION.log" 2>&1 || echo "paired analysis failed (non-fatal; rerun offline)" >&2 ;; esac
    echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown} ngpu=$NGPU models=$MODELS" > "$WORK/info.txt"
    if [ $RC -ne 0 ]; then finish _PARTIAL; echo "c1b_night: failed jobs, partial results zipped" >&2; exit 6; fi
    ;;
  c2_llm_lora)
    # C2: LoRA-adapted LLM classifier (single-pass prompt classification, rule-1 safe; no anti head). Needs the user's approval: C2_CONFIRM=1
    # (given 2026-12-03, recorded in kaggle-run.yml and cycles.md C2). Session k = one track (1 EN | 2 ES | 3 EU), seeds 42/123/2024,
    # 5 folds + official dev per seed, seed-major, resume-safe per job, one process per GPU, stops STARTING jobs BUDGET_HOURS-0.75h after start.
    [ "${C2_CONFIRM:-0}" = "1" ] || { echo "c2_llm_lora needs the user's approval: set C2_CONFIRM=1" >&2; exit 7; }
    START="$(date +%s)"; BUDGET_H="${BUDGET_HOURS:-10}"
    cd "$(dirname "$0")"; c1_install; task_data
    export HF_HOME="${HF_HOME:-${WORK%/}_hf}"   # model cache OUTSIDE $WORK (15 GB must not land in the result zip)
    DEADLINE=$((START + $(python3 -c "print(int(($BUDGET_H - 0.75) * 3600))")))
    case "$SESSION" in ''|*[!0-9]*) echo "session must be an integer" >&2; exit 3 ;; esac
    CFG=configs/c2_llm_lora_qwen25_7b.json
    TR="$(PYTHONPATH=src python3 -c "from dico_nli.c2_llm_lora import run as r; print(' '.join(map(str, r.session_tracks(r.c1run.load_config(['--config','$CFG']), $SESSION))))")" || exit 3
    C2="$WORK/c2"; RC=0
    echo "c2_llm_lora session=$SESSION tracks=[$TR] ngpu=$NGPU deadline_in_s=$((DEADLINE - START)) hf_home=$HF_HOME"
    # smoke gate: first candidate (model, quant) that loads, trains 2 steps, gives finite probabilities and a valid OOF/json format wins; else exit 5
    CANDS="$(PYTHONPATH=src python3 -c "import json; [print(c['model'], c['quant']) for c in json.load(open('$CFG'))['candidates']]" </dev/null)"
    MODEL=""; QUANT=""
    while read -r m q; do
      [ -n "$m" ] || continue
      rm -rf "$WORK/c2_smoke"
      if CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python3 -m dico_nli.c2_llm_lora.run --smoke --model "$m" --quant "$q" --root "$ROOT" --out "$WORK/c2_smoke" </dev/null \
         && PYTHONPATH=src python3 -m dico_nli.c1b.check_smoke "$WORK/c2_smoke" </dev/null; then
        MODEL="$m"; QUANT="$q"; break
      fi
      echo "SMOKE GATE: candidate $m ($q) failed; trying the next" >&2
    done <<< "$CANDS"
    [ -n "$MODEL" ] || { echo "SMOKE GATE FAILED for every candidate" >&2; exit 5; }
    echo "c2 model: $MODEL quant=$QUANT"
    PYTHONPATH=src python3 -m dico_nli.c2_llm_lora.run --mode project --out "$WORK/c2_smoke" </dev/null || echo "projection failed (non-fatal)" >&2
    par dico_nli.c2_llm_lora.run --model "$MODEL" --quant "$QUANT" --tracks $TR --root "$ROOT" --out "$C2" --deadline-epoch "$DEADLINE" || RC=1
    [ -d "$C2/jobs" ] && { PYTHONPATH=src python3 -m dico_nli.c2_llm_lora.run --mode aggregate --root "$ROOT" --out "$C2" || RC=1; }
    echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown} ngpu=$NGPU model=$MODEL quant=$QUANT tracks=$TR" > "$WORK/info.txt"
    if [ $RC -ne 0 ]; then finish _PARTIAL; echo "c2_llm_lora: failed jobs, partial results zipped" >&2; exit 6; fi
    ;;
  *)
    echo "unknown STAGE=$STAGE" >&2; exit 3 ;;
esac

finish
