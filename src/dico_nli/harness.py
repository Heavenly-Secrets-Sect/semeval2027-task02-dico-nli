"""Session harness helpers (pure python, no torch): absolute deadline, job-start guard, heartbeat, partial result zips.

Learned from a Kaggle session killed at its hard limit with 16 GPU-h of work lost because results were zipped only at a
normal exit. run_kaggle.sh exports:
    SESSION_T0   unix time taken at the very top of run_kaggle.sh
    HARD_STOP    SESSION_T0 + (BUDGET_HOURS - 1.25) h: no job may START if its estimate would cross it
    DICO_WORK / DICO_PARTIAL   the stage work dir and the partial zip path ($OUT/<stage>_s<k>_partial.zip)

    python -m dico_nli.harness snapshot      # atomically (re)write the partial zip from $DICO_WORK (results/logs only)
    python -m dico_nli.harness hard-stop T0 BUDGET_HOURS
"""
from __future__ import annotations

import os
import sys
import time
import zipfile
from pathlib import Path

MARGIN_H = 1.25          # HARD_STOP = T0 + (budget - MARGIN_H) h; the bot's hard limit is budget + 0.5 h
SAFETY = 1.3             # estimate = measured prior x 1.3
KEEP_SUFFIXES = (".json", ".csv", ".txt", ".log", ".md", ".jsonl")
MAX_FILE_BYTES = 20 * 1024 * 1024
SKIP_PARTS = ("hf", "hf_cache", ".cache", "__pycache__", "huggingface")


def hard_stop(t0: float, budget_hours: float, margin_h: float = MARGIN_H) -> float:
    return t0 + (budget_hours - margin_h) * 3600.0


def env_hard_stop() -> float | None:
    v = os.environ.get("HARD_STOP")
    return float(v) if v else None


class Budget:
    """Job-start guard. Rate = max observed seconds per unit of job size (failed jobs count too); before the first measurement
    the configured prior is used. A job of `size` may start only if now + SAFETY * rate * size <= hard_stop."""

    def __init__(self, hard_stop_epoch: float | None, prior_sec_per_unit: float = 0.0, t0: float | None = None,
                 clock=time.time, log=print):
        self.stop, self.rate, self.clock, self.log = hard_stop_epoch, float(prior_sec_per_unit), clock, log
        self.t0 = t0 if t0 is not None else float(os.environ.get("SESSION_T0", clock()))
        self.measured = 0

    def estimate(self, size: float) -> float:
        return SAFETY * self.rate * size

    def can_start(self, size: float) -> bool:
        if self.stop is None:
            return True
        return self.clock() + self.estimate(size) <= self.stop

    def record(self, seconds: float, size: float) -> None:
        """Every finished job, failed ones included (a slow failure is still time spent)."""
        if size > 0:
            self.rate = max(self.rate, seconds / size)  # never below the prior: the prior is itself a measured rate
            self.measured += 1

    def heartbeat(self, what: str) -> str:
        now = self.clock()
        rem = "n/a" if self.stop is None else f"{(self.stop - now) / 3600:.2f}h"
        line = f"HB {time.strftime('%H:%M:%S', time.gmtime(now))} {what} elapsed={(now - self.t0) / 3600:.2f}h to_hard_stop={rem}"
        self.log(line, flush=True) if self.log is print else self.log(line)
        return line


def _keep(path: Path, root: Path) -> bool:
    rel = path.relative_to(root)
    if any(p in SKIP_PARTS for p in rel.parts[:-1]):
        return False
    if path.suffix.lower() not in KEEP_SUFFIXES or path.name.endswith(".tmp"):
        return False
    try:
        return path.stat().st_size <= MAX_FILE_BYTES
    except OSError:
        return False


def write_partial_zip(work: Path, dest: Path) -> int:
    """Zip results/logs of `work` to a temp name next to `dest`, then rename atomically. Returns the number of files."""
    work, dest = Path(work), Path(dest)
    if not work.is_dir():
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.{int(time.time() * 1000)}.tmp"
    n = 0
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(work.rglob("*")):
                if p.is_file() and _keep(p, work):
                    try:
                        z.write(p, p.relative_to(work).as_posix()); n += 1
                    except OSError:  # a file replaced while zipping: the next snapshot gets it
                        pass
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return n


def snapshot_from_env() -> int:
    work, dest = os.environ.get("DICO_WORK"), os.environ.get("DICO_PARTIAL")
    if not work or not dest:
        return 0
    try:
        return write_partial_zip(Path(work), Path(dest))
    except Exception as e:  # noqa: BLE001  (a failed snapshot must never kill a job)
        print(f"partial snapshot failed: {e!r}", file=sys.stderr, flush=True)
        return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["snapshot"]:
        n = snapshot_from_env()
        print(f"partial zip: {n} files -> {os.environ.get('DICO_PARTIAL')}", flush=True)
        return 0
    if argv[:1] == ["hard-stop"] and len(argv) == 3:
        print(int(hard_stop(float(argv[1]), float(argv[2]))))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
