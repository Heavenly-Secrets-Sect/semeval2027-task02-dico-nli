#!/usr/bin/env bash
# One Kaggle session. Contract: resume-safe, a result zip in $CI_OUTPUT_DIR even if the session is killed, non-zero exit on failure.
# Launcher clones the repo into /kaggle/temp/repo; nothing is installed yet.
#
# Harness (hub brief 2026-12-03, mandatory): the bot sets Kaggle's hard limit to BUDGET_HOURS + 0.5 h.
#   SESSION_T0 = the very top of this script; HARD_STOP = SESSION_T0 + (BUDGET_HOURS - 1.25) h. No job STARTS if its estimate
#   (measured prior x 1.3, failed jobs included; dico_nli.harness.Budget) would cross HARD_STOP.
#   The OUTER shell runs the stage (INNER shell) under `timeout --signal=TERM --kill-after=300` until HARD_STOP + 30 min,
#   keeps $OUT/<stage>_s<k>_partial.zip fresh (after every job, and every 5 min from a setsid loop), and on any exit writes the
#   final <stage>_s<k>[ _PARTIAL | _TIMEOUT | _FAILED ].zip and removes the partial zip. TERM/INT also writes a zip.
SESSION_T0="${SESSION_T0:-$(date +%s)}"
set -euo pipefail
SESSION="${1:?session}"
STAGE="${STAGE:-smoke}"
OUT="${CI_OUTPUT_DIR:-/kaggle/working}"
WORK="${CI_WORK_DIR:-/kaggle/temp/work}"
BUDGET_HOURS="${BUDGET_HOURS:-9}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SELF="$HERE/$(basename "$0")"
cd "$HERE"
HARD_STOP="${HARD_STOP:-$(PYTHONPATH=src python3 -m dico_nli.harness hard-stop "$SESSION_T0" "$BUDGET_HOURS")}"
export SESSION_T0 HARD_STOP BUDGET_HOURS
export DICO_WORK="$WORK" DICO_PARTIAL="$OUT/${STAGE}_s${SESSION}_partial.zip"

# =============================================================================================== OUTER
if [ -z "${DICO_INNER:-}" ]; then
  mkdir -p "$OUT" "$WORK"
  exec > >(tee -a "$WORK/session.log") 2>&1   # everything lands in the zip (also on failure)
  ZIPPED=""; SNAP_PID=""; INNER_PID=""
  final_zip() {  # final_zip <suffix>: exactly one final zip, partial removed
    if [ -n "$ZIPPED" ]; then return 0; fi
    ZIPPED=1
    sleep 1  # let tee flush
    ( cd "$WORK" && zip -qr "$OUT/${STAGE}_s${SESSION}${1:-}.zip" . -x '*.tmp' ) || true
    rm -f "$DICO_PARTIAL"
    ls -l "$OUT" || true
  }
  stop_snapshots() { if [ -n "$SNAP_PID" ]; then kill -TERM -- "-$SNAP_PID" 2>/dev/null || kill -TERM "$SNAP_PID" 2>/dev/null || true; fi; SNAP_PID=""; return 0; }
  on_term() {
    echo "OUTER: received TERM/INT at $(( ($(date +%s) - SESSION_T0) / 60 )) min: zipping what exists" >&2
    if [ -n "$INNER_PID" ]; then kill -TERM "$INNER_PID" 2>/dev/null || true; fi
    stop_snapshots
    echo "killed by TERM/INT" > "$WORK/KILLED.txt"
    final_zip _KILLED
    exit 143
  }
  on_exit() {  # any exit without a zip yet -> FAILED zip
    local rc=$?
    stop_snapshots
    if [ -z "$ZIPPED" ]; then echo "EXIT rc=$rc without a zip: zipping $WORK as FAILED" >&2; final_zip _FAILED; fi
  }
  trap on_term TERM INT
  trap on_exit EXIT
  NOW="$(date +%s)"
  LIMIT=$(( HARD_STOP + 1800 - NOW ))
  [ "$LIMIT" -gt 60 ] || LIMIT=60
  echo "HB session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown} t0=$SESSION_T0 budget_h=$BUDGET_HOURS hard_stop_in=$(( (HARD_STOP - NOW) / 60 )) min timeout=${LIMIT}s"
  # background CPU job in its own session/process group, killed explicitly (never an unbounded wait)
  # (subshells drop the outer traps first, so a failing background command can never write a zip)
  LOOP="while sleep 300 && kill -0 $$ 2>/dev/null; do PYTHONPATH=src python3 -m dico_nli.harness snapshot >/dev/null 2>&1 || true; done"  # ends with the outer shell
  if command -v setsid >/dev/null 2>&1; then ( trap - EXIT TERM INT; exec setsid bash -c "$LOOP" </dev/null >/dev/null 2>&1 ) &
  else echo "setsid not found: snapshot loop without its own process group" >&2; ( trap - EXIT TERM INT; exec bash -c "$LOOP" </dev/null >/dev/null 2>&1 ) &
  fi
  SNAP_PID=$!
  set +e
  ( trap - EXIT TERM INT; DICO_INNER=1 exec timeout --signal=TERM --kill-after=300 "$LIMIT" bash "$SELF" "$SESSION" ) &
  INNER_PID=$!
  wait "$INNER_PID"; RC=$?
  set -e
  INNER_PID=""
  stop_snapshots
  echo "HB inner exit rc=$RC elapsed=$(( ($(date +%s) - SESSION_T0) / 60 )) min"
  case "$RC" in
    0) final_zip "" ;;
    6) final_zip _PARTIAL ;;                                     # some jobs failed; finished ones are valid
    124|137) echo "inner work timed out at HARD_STOP + 30 min (rc=$RC)" > "$WORK/TIMEOUT.txt"; final_zip _TIMEOUT ;;
    *) final_zip _FAILED ;;
  esac
  exit "$RC"
fi

# =============================================================================================== INNER (stage work, no zipping here)
if [ "$STAGE" = "ff_test" ] && [ "${FF_ALLOW_CPU:-0}" = "1" ] && ! nvidia-smi -L 2>/dev/null | grep -q GPU; then
  NGPU=0   # ff_test CPU fallback session (FF_PARTS=enc, accelerator: none): mDeBERTa only
else
  nvidia-smi -L | grep -q GPU || { echo "no GPU" >&2; exit 2; }
  NGPU="$(nvidia-smi -L | grep -c GPU)"
fi

task_data() {  # clones the public task repo OUTSIDE $WORK so task data never lands in the result zip
  ROOT="${DICO_ROOT:-${WORK%/}_task-repo}"
  if [ ! -d "$ROOT/final_data" ]; then
    git clone --depth 1 "${DICO_TASK_REPO:-https://github.com/ilopezgazpio/SemEval-2027-Task-X-DiCo-NLI}" "$ROOT"
  fi
}
par() {  # par <module> <args...>: one worker per GPU, jobs sharded i/NGPU; bounded by timeout (same process group); fails if any worker fails
  local mod="$1"; shift; local pids=() g rc=0
  for ((g = 0; g < NGPU; g++)); do
    CUDA_VISIBLE_DEVICES=$g PYTHONPATH=src python3 -m "$mod" "$@" --shard "$g/$NGPU" </dev/null &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  return $rc
}
c1_install() { pip install -q -r requirements-c1.txt; }
info() { echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown} ngpu=$NGPU $*" > "$WORK/info.txt"; }
ff_env() {  # FF stages: pinned env of the last successful round (c3-r4 = requirements-c3.txt), task repo, caches OUTSIDE $WORK
  pip install -q -r requirements-c3.txt 2>&1 | tee "$WORK/pip_install.log"   # pipefail: a failed install stops the session
  pip freeze > "$WORK/pip_freeze.txt"
  task_data
  export HF_HOME="${HF_HOME:-${WORK%/}_hf}"
  export FF_STORE="${FF_STORE:-${WORK%/}_ff}"   # adapters, downloaded artifacts and test inputs: never in the result zip
  mkdir -p "$FF_STORE"
  case "$SESSION" in ''|*[!0-9]*) echo "session must be an integer" >&2; exit 3 ;; esac
}
ff_rule1() {  # by file path: Kaggle's image ships another top-level 'tests' package
  for f in test_rule1.py test_ff.py; do
    DICO_ROOT="$ROOT" PYTHONPATH=src python3 -m unittest discover -s tests -p "$f" -q </dev/null > "$WORK/unit_${f%.py}.log" 2>&1 \
      || { cat "$WORK/unit_${f%.py}.log" >&2; echo "SELF-SMOKE FAIL unit tests $f" >&2; exit 5; }
  done
  echo "SELF-SMOKE PASS rule-1 + ff unit tests"
}

case "$STAGE" in
  smoke)
    nvidia-smi > "$WORK/gpu.txt"; info
    ;;
  baseline)
    task_data
    if [ ! -f "$WORK/baseline/summary.json" ]; then
      PYTHONPATH=src python3 -m dico_nli.analysis.baseline --root "$ROOT" --out "$WORK/baseline" --cycle "${CYCLE:-C0}"
    fi
    test -f "$WORK/baseline/summary.json" || { echo "baseline produced no summary" >&2; exit 4; }
    info
    ;;
  c1_smoke)
    c1_install; task_data
    for arm in plain anti; do
      PYTHONPATH=src python3 -m dico_nli.c1.run --smoke --arm "$arm" --lambdas 0.5 --root "$ROOT" --out "$WORK/c1_smoke" || exit 5
    done
    PYTHONPATH=src python3 -m dico_nli.c1.run --mode aggregate --root "$ROOT" --out "$WORK/c1_smoke" --cycle C1smoke
    info
    ;;
  c1_encoder)
    c1_install; task_data
    C1="$WORK/c1"; RC=0
    par dico_nli.c1.run --arm plain --tracks 1 --root "$ROOT" --out "$C1" || RC=1
    if [ $RC -eq 0 ]; then
      PYTHONPATH=src python3 -m dico_nli.c1.run --mode select-lambda --out "$C1" || RC=1
      BEST="$(cat "$C1/best_lambda.txt" 2>/dev/null || echo 0)"
      LAMS="0"; [ "$BEST" != "0" ] && LAMS="0 $BEST"
      par dico_nli.c1.run --arm plain --tracks 2 3 4 --lambdas $LAMS --root "$ROOT" --out "$C1" || RC=1
      par dico_nli.c1.run --arm anti --tracks 1 2 3 4 --root "$ROOT" --out "$C1" || RC=1
    fi
    PYTHONPATH=src python3 -m dico_nli.c1.run --mode aggregate --root "$ROOT" --out "$C1" || RC=1
    info
    [ $RC -eq 0 ] || { echo "c1_encoder: failed jobs, partial results" >&2; exit 6; }
    ;;
  c1b_night)
    # C1b (already run): encoder comparison, plain head only. Job-start guard: HARD_STOP (exported above).
    c1_install; task_data
    case "$SESSION" in ''|*[!0-9]*) echo "session must be an integer" >&2; exit 3 ;; esac
    MODELS="$(PYTHONPATH=src python3 -c "from dico_nli.c1b import models as m; print(' '.join(m.session_plan(m.load('configs/c1b_encoders.json'), $SESSION)['models']))")" || exit 3
    MIXED="$(PYTHONPATH=src python3 -c "from dico_nli.c1b import models as m; print(int(m.session_plan(m.load('configs/c1b_encoders.json'), $SESSION)['mixed']))")" || exit 3
    TR="1 2 3"; [ "$MIXED" = "1" ] && TR="1 2 3 4"
    C1B="$WORK/c1b"; RC=0
    for key in $MODELS; do
      PYTHONPATH=src python3 -m dico_nli.c1b.run --model-key "$key" --smoke --root "$ROOT" --out "$WORK/c1b_smoke" || { echo "SMOKE GATE FAILED for $key" >&2; exit 5; }
      if ! grep -q '"skip": true' "$WORK/c1b_smoke/$key/resolved_model.json" 2>/dev/null; then
        PYTHONPATH=src python3 -m dico_nli.c1b.check_smoke "$WORK/c1b_smoke/$key" || { echo "SMOKE OUTPUT CHECK FAILED for $key" >&2; exit 5; }
      fi
    done
    for key in $MODELS; do
      par dico_nli.c1b.run --model-key "$key" --tracks $TR --root "$ROOT" --out "$C1B" --deadline-epoch "$HARD_STOP" || RC=1
    done
    RUNS=""
    for key in $MODELS; do
      [ -d "$C1B/$key/jobs" ] || continue
      PYTHONPATH=src python3 -m dico_nli.c1b.run --model-key "$key" --mode aggregate --root "$ROOT" --out "$C1B" || RC=1
      RUNS="$RUNS $key=$C1B/$key"
    done
    case " $RUNS " in *" mdeberta="*) PYTHONPATH=src python3 -m dico_nli.analysis.paired_dev --runs $RUNS --reference mdeberta --root "$ROOT" --out "$C1B/paired_session$SESSION.json" > "$C1B/paired_session$SESSION.log" 2>&1 || echo "paired analysis failed (non-fatal; rerun offline)" >&2 ;; esac
    info "models=$MODELS"
    [ $RC -eq 0 ] || { echo "c1b_night: failed jobs, partial results" >&2; exit 6; }
    ;;
  c2_llm_lora)
    # C2 (already run): needs C2_CONFIRM=1 (user approval 2026-12-03). Job-start guard: HARD_STOP.
    [ "${C2_CONFIRM:-0}" = "1" ] || { echo "c2_llm_lora needs the user's approval: set C2_CONFIRM=1" >&2; exit 7; }
    c1_install; task_data
    export HF_HOME="${HF_HOME:-${WORK%/}_hf}"   # model cache OUTSIDE $WORK
    case "$SESSION" in ''|*[!0-9]*) echo "session must be an integer" >&2; exit 3 ;; esac
    CFG=configs/c2_llm_lora_qwen25_7b.json
    TR="$(PYTHONPATH=src python3 -c "from dico_nli.c2_llm_lora import run as r; print(' '.join(map(str, r.session_tracks(r.c1run.load_config(['--config','$CFG']), $SESSION))))")" || exit 3
    C2="$WORK/c2"; RC=0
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
    PYTHONPATH=src python3 -m dico_nli.c2_llm_lora.run --mode project --out "$WORK/c2_smoke" </dev/null || echo "projection failed (non-fatal)" >&2
    par dico_nli.c2_llm_lora.run --model "$MODEL" --quant "$QUANT" --tracks $TR --root "$ROOT" --out "$C2" --deadline-epoch "$HARD_STOP" || RC=1
    [ -d "$C2/jobs" ] && { PYTHONPATH=src python3 -m dico_nli.c2_llm_lora.run --mode aggregate --root "$ROOT" --out "$C2" || RC=1; }
    info "model=$MODEL quant=$QUANT tracks=$TR"
    [ $RC -eq 0 ] || { echo "c2_llm_lora: failed jobs, partial results" >&2; exit 6; }
    ;;
  c3_round)
    # C3. c3-r1: C3_CONFIG unset (configs/c3_round.json, already run). c3-r2: C3_CONFIG=configs/c3r2_round.json, pinned env,
    # every session first SELF-SMOKES each of its steps end to end (load -> 2 train steps in train mode on the longest rows at the
    # real micro-batch -> predict -> official scorer -> rule-1 checks -> partial zip) and exits 5 within minutes on ANY failure.
    export C3_CONFIG="${C3_CONFIG:-configs/c3_round.json}"
    if [ "$C3_CONFIG" = "configs/c3_round.json" ]; then c1_install; else
      pip install -q -r requirements-c3.txt 2>&1 | tee "$WORK/pip_install.log"   # pipefail: a failed install stops the session
      pip freeze > "$WORK/pip_freeze.txt"
    fi
    task_data
    export HF_HOME="${HF_HOME:-${WORK%/}_hf}"   # model caches OUTSIDE $WORK (never in a result zip)
    case "$SESSION" in ''|*[!0-9]*) echo "session must be an integer" >&2; exit 3 ;; esac
    STEPS="$(PYTHONPATH=src python3 -m dico_nli.c3.run --list-steps --session "$SESSION")" || exit 3
    C3="$WORK/c3"; RC=0
    echo "HB c3_round session=$SESSION config=$C3_CONFIG steps=[$STEPS] ngpu=$NGPU hf_token=$([ -n "${HF_TOKEN:-}" ] && echo present || echo absent)"
    # by file path: Kaggle's image ships another top-level 'tests' package that shadows ours (c3-r2 s10/s13 died here)
    PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_rule1.py' -q </dev/null > "$WORK/rule1_tests.log" 2>&1 \
      || { cat "$WORK/rule1_tests.log" >&2; echo "SELF-SMOKE FAIL rule-1 tests" >&2; exit 5; }
    echo "SELF-SMOKE PASS rule-1 tests"
    for step in $STEPS; do
      echo "HB self-smoke $step start elapsed=$(( ($(date +%s) - SESSION_T0) / 60 )) min"
      if ! CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python3 -m dico_nli.c3.run --step "$step" --smoke --root "$ROOT" --out "$C3" --ngpu "$NGPU" </dev/null; then
        echo "SELF-SMOKE FAIL $step" >&2; exit 5
      fi
      if [ -d "$C3/smoke/$step/jobs" ] && ! PYTHONPATH=src python3 -m dico_nli.c1b.check_smoke "$C3/smoke/$step" </dev/null; then
        echo "SELF-SMOKE FAIL $step (output check)" >&2; exit 5
      fi
      if [ -f "$C3/$step/SKIPPED.txt" ]; then echo "SELF-SMOKE FAIL $step: SKIPPED $(cat "$C3/$step/SKIPPED.txt")" >&2; exit 5; fi
      PYTHONPATH=src python3 -m dico_nli.harness snapshot || { echo "SELF-SMOKE FAIL $step (partial zip)" >&2; exit 5; }
      echo "SELF-SMOKE PASS $step elapsed=$(( ($(date +%s) - SESSION_T0) / 60 )) min"
    done
    unset HF_TOKEN || true            # every model is in the cache now; workers never see the token
    export HF_HUB_OFFLINE=1
    if [ "${C3_SMOKE_ONLY:-0}" = "1" ]; then info "smoke_only steps=[$STEPS]"; exit 0; fi
    for step in $STEPS; do
      echo "HB step $step start elapsed=$(( ($(date +%s) - SESSION_T0) / 60 )) min to_hard_stop=$(( (HARD_STOP - $(date +%s)) / 60 )) min"
      par dico_nli.c3.run --step "$step" --root "$ROOT" --out "$C3" || RC=1
      PYTHONPATH=src python3 -m dico_nli.c3.run --step "$step" --mode aggregate --root "$ROOT" --out "$C3" </dev/null || RC=1
      if [ -z "$(ls "$C3/$step"/jobs/*/*.json "$C3/$step"/track*/check.json 2>/dev/null | head -1)" ]; then
        echo "STEP $step produced NO result" >&2; RC=1     # never 'done' when nothing ran
      fi
      if [ -f "$C3/$step/STOPPED_AT_DEADLINE.txt" ]; then
        echo "STEP $step stopped at the job-start deadline guard: incomplete (resume-safe partial results)" >&2; RC=1   # c3-r4: never 'done' when cut short
      fi
      PYTHONPATH=src python3 -m dico_nli.harness snapshot || true
      echo "HB step $step end elapsed=$(( ($(date +%s) - SESSION_T0) / 60 )) min"
    done
    info "config=$C3_CONFIG steps=[$STEPS]"
    [ $RC -eq 0 ] || { echo "c3_round: some jobs failed or a step produced nothing; finished results are valid" >&2; exit 6; }
    ;;
  ff_fit)
    # FINAL-FIT (cycles.md card FF, PROTOCOL 2026-12-12), BEFORE the test release: train+dev LoRA fits of the frozen system's LLM
    # components (session 1 Qwen2.5-7B EN/ES, session 2 Latxa-8B EU; 5 seeds each), adapters pushed to the PRIVATE HF repo
    # (configs/ff_round.json hf_repo), resume-safe (a job already on HF is skipped). Needs HF_TOKEN with write scope (never printed).
    ff_env
    echo "HB ff_fit session=$SESSION ngpu=$NGPU hf_token=$([ -n "${HF_TOKEN:-}" ] && echo present || echo absent) store=$FF_STORE"
    ff_rule1
    # SELF-SMOKE: private-repo check + tiny upload; the real job path on the first job (load the real base, 2 steps in TRAIN mode
    # on the 64 longest rows at the real micro-batch, save adapter, reload from disk, batch-1 predict the 16 longest dev rows,
    # official scorer, upload + verify under _smoke/, remove)
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python3 -m dico_nli.ff.run fit --session "$SESSION" --smoke --root "$ROOT" --work "$WORK" --store "$FF_STORE" </dev/null \
      || { echo "SELF-SMOKE FAIL ff_fit" >&2; exit 5; }
    PYTHONPATH=src python3 -m dico_nli.harness snapshot || { echo "SELF-SMOKE FAIL (partial zip)" >&2; exit 5; }
    echo "SELF-SMOKE PASS ff_fit elapsed=$(( ($(date +%s) - SESSION_T0) / 60 )) min"
    RC=0
    par dico_nli.ff.run fit --session "$SESSION" --root "$ROOT" --work "$WORK" --store "$FF_STORE" || RC=1
    PYTHONPATH=src python3 -m dico_nli.ff.run fit-summary --session "$SESSION" --work "$WORK" </dev/null || RC=1
    [ -f "$WORK/ff_fit/STOPPED_AT_DEADLINE.txt" ] && { echo "ff_fit stopped at the job-start deadline guard: incomplete" >&2; RC=1; }
    info "ff_fit"
    [ $RC -eq 0 ] || { echo "ff_fit: some fits failed or are missing on HF; finished adapters are valid (re-release resumes)" >&2; exit 6; }
    ;;
  ff_test)
    # TEST-TIME (cycles.md card FF), released after the test data appears. FF_TEST_SOURCE=hf (default: the owner's private HF
    # dataset, configs/ff_round.json test_hf_repo) | repo | dir | rehearsal (blind dev copy, before the release). Downloads the
    # adapters (read access only), predicts at batch 1, refits mDeBERTa on train+dev, ensembles (frozen rule + fallbacks),
    # writes track<t>_predictions.csv and validates them with the organizers' validator. FF_PARTS="enc" + FF_ALLOW_CPU=1 =
    # CPU fallback session (mDeBERTa only; combine sessions locally with ff.package final).
    ff_env
    echo "HB ff_test session=$SESSION ngpu=$NGPU source=${FF_TEST_SOURCE:-hf} parts=${FF_PARTS:-llm enc} hf_token=$([ -n "${HF_TOKEN:-}" ] && echo present || echo absent)"
    ff_rule1
    PYTHONPATH=src python3 -m dico_nli.ff.run test-prepare --session "$SESSION" --root "$ROOT" --work "$WORK" --store "$FF_STORE" </dev/null \
      || { echo "SELF-SMOKE FAIL test-prepare (test input / artifacts)" >&2; exit 5; }
    LLMS="$(PYTHONPATH=src python3 -m dico_nli.ff.run list-llm --session "$SESSION")" || exit 3
    for c in $LLMS; do
      CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python3 -m dico_nli.ff.run test-llm --component "$c" --smoke --root "$ROOT" --work "$WORK" </dev/null \
        || { echo "SELF-SMOKE FAIL test-llm $c" >&2; exit 5; }
    done
    case " ${FF_PARTS:-llm enc} " in *" enc "*)
      CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python3 -m dico_nli.ff.run test-enc --session "$SESSION" --smoke --root "$ROOT" --work "$WORK" </dev/null \
        || { echo "SELF-SMOKE FAIL test-enc" >&2; exit 5; } ;;
    esac
    PYTHONPATH=src python3 -m dico_nli.ff.run test-validator-smoke --root "$ROOT" --work "$WORK" </dev/null || { echo "SELF-SMOKE FAIL validator" >&2; exit 5; }
    PYTHONPATH=src python3 -m dico_nli.harness snapshot || { echo "SELF-SMOKE FAIL (partial zip)" >&2; exit 5; }
    echo "SELF-SMOKE PASS ff_test elapsed=$(( ($(date +%s) - SESSION_T0) / 60 )) min"
    unset HF_TOKEN || true            # adapters, test input and every model are local now; workers never see the token
    export HF_HUB_OFFLINE=1
    RC=0
    if [ -n "$LLMS" ]; then           # phase A: LLM components, one GPU each (round robin), adapters in turn, batch 1
      G="$NGPU"; [ "$G" -ge 1 ] || G=1
      pids=()
      for ((g = 0; g < G; g++)); do
        ( i=0; rc=0
          for c in $LLMS; do
            if [ $(( i % G )) -eq "$g" ]; then
              CUDA_VISIBLE_DEVICES=$g PYTHONPATH=src python3 -m dico_nli.ff.run test-llm --component "$c" --root "$ROOT" --work "$WORK" </dev/null || rc=1
            fi
            i=$((i + 1))
          done; exit $rc ) &
        pids+=($!)
      done
      for p in "${pids[@]}"; do wait "$p" || RC=1; done
      PYTHONPATH=src python3 -m dico_nli.harness snapshot || true
    fi
    case " ${FF_PARTS:-llm enc} " in *" enc "*)   # phase B: mDeBERTa refits, jobs sharded over the GPUs (CPU: one process)
      if [ "$NGPU" -ge 1 ]; then par dico_nli.ff.run test-enc --session "$SESSION" --root "$ROOT" --work "$WORK" || RC=1
      else PYTHONPATH=src python3 -m dico_nli.ff.run test-enc --session "$SESSION" --root "$ROOT" --work "$WORK" </dev/null || RC=1; fi ;;
    esac
    [ -f "$WORK/ff_test/STOPPED_AT_DEADLINE.txt" ] && { echo "ff_test stopped at the job-start deadline guard" >&2; RC=1; }
    FRC=0; PYTHONPATH=src python3 -m dico_nli.ff.run test-final --root "$ROOT" --work "$WORK" </dev/null || FRC=$?
    info "ff_test source=${FF_TEST_SOURCE:-hf}"
    [ "$FRC" -eq 0 ] || [ "$FRC" -eq 6 ] || { echo "ff_test: ensemble/validation failed (rc $FRC)" >&2; exit 1; }
    [ $RC -eq 0 ] && [ "$FRC" -eq 0 ] || { echo "ff_test: valid files written but some component/seed/track failed or fell back (see ff_test/summary.json)" >&2; exit 6; }
    ;;
  *)
    echo "unknown STAGE=$STAGE" >&2; exit 3 ;;
esac
exit 0
