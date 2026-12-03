"""Harness tests: absolute deadline, job-start guard (prior x 1.3, failed jobs count), heartbeat, atomic partial zips, and the
outer/inner run_kaggle.sh contract (a zip on failure, partial zip removed). Seconds, no GPU, no downloads."""
import os
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

from dico_nli import harness

REPO = Path(__file__).resolve().parents[1]


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


class Deadline(unittest.TestCase):
    def test_hard_stop(self):
        self.assertEqual(harness.hard_stop(1000, 9), 1000 + 7.75 * 3600)
        self.assertEqual(harness.main(["hard-stop", "1000", "9"]), 0)

    def test_budget_prior_measured_and_failed(self):
        clk, lines = Clock(0), []
        b = harness.Budget(10_000, prior_sec_per_unit=1.0, t0=0, clock=clk, log=lines.append)
        self.assertTrue(b.can_start(7000))          # 1.3 * 7000 = 9100 <= 10000
        self.assertFalse(b.can_start(8000))         # 10400 > 10000
        b.record(seconds=3000, size=1000)           # a slow (possibly failed) job raises the rate to 3 s/unit
        self.assertEqual(b.rate, 3.0)
        b.record(seconds=10, size=1000)             # a fast job never lowers it
        self.assertEqual(b.rate, 3.0)
        clk.t = 5000
        self.assertTrue(b.can_start(1000))          # 5000 + 3900 <= 10000
        self.assertFalse(b.can_start(1300))         # 5000 + 5070 > 10000
        line = b.heartbeat("start x")
        self.assertIn("elapsed=1.39h", line); self.assertIn("to_hard_stop=1.39h", line); self.assertEqual(lines, [line])

    def test_no_deadline_and_env(self):
        self.assertTrue(harness.Budget(None, 1.0).can_start(1e12))
        old = os.environ.pop("HARD_STOP", None)
        try:
            self.assertIsNone(harness.env_hard_stop())
            os.environ["HARD_STOP"] = "123"
            self.assertEqual(harness.env_hard_stop(), 123.0)
        finally:
            os.environ.pop("HARD_STOP", None)
            if old is not None:
                os.environ["HARD_STOP"] = old


class PartialZip(unittest.TestCase):
    def test_contents_and_atomicity(self):
        with tempfile.TemporaryDirectory() as d:
            work, out = Path(d) / "work", Path(d) / "out"
            (work / "c3" / "jobs").mkdir(parents=True); (work / "hf" / "models").mkdir(parents=True)
            (work / "c3" / "jobs" / "a.json").write_text("{}")
            (work / "c3" / "oof.csv").write_text("x")
            (work / "session.log").write_text("log")
            (work / "c3" / "model.safetensors").write_bytes(b"0" * 10)
            (work / "c3" / "x.json.tmp").write_text("{}")
            (work / "hf" / "models" / "config.json").write_text("{}")
            (work / "c3" / "big.csv").write_bytes(b"0" * (harness.MAX_FILE_BYTES + 1))
            dest = out / "c3_round_s1_partial.zip"
            self.assertEqual(harness.write_partial_zip(work, dest), 3)
            self.assertEqual(sorted(zipfile.ZipFile(dest).namelist()), ["c3/jobs/a.json", "c3/oof.csv", "session.log"])
            (work / "c3" / "jobs" / "b.json").write_text("{}")
            harness.write_partial_zip(work, dest)     # replaced in place, no temp file left behind
            self.assertIn("c3/jobs/b.json", zipfile.ZipFile(dest).namelist())
            self.assertEqual([p.name for p in out.iterdir()], [dest.name])

    def test_snapshot_from_env_is_a_noop_without_env(self):
        env = {k: os.environ.pop(k) for k in ("DICO_WORK", "DICO_PARTIAL") if k in os.environ}
        try:
            self.assertEqual(harness.snapshot_from_env(), 0)
        finally:
            os.environ.update(env)


@unittest.skipUnless(shutil.which("timeout") and shutil.which("zip"), "needs GNU timeout and zip")
class Script(unittest.TestCase):
    def test_contract_lines(self):
        s = (REPO / "run_kaggle.sh").read_text()
        for needle in ("SESSION_T0=", "timeout --signal=TERM --kill-after=300", "setsid", "_partial.zip", "trap on_term TERM INT",
                       "harness hard-stop", "_TIMEOUT", "_FAILED", "_PARTIAL"):
            self.assertIn(needle, s)
        self.assertLess(s.index("SESSION_T0="), s.index("set -euo pipefail"))  # T0 is the very first statement

    def test_failed_inner_still_leaves_a_zip_and_no_partial(self):
        """Without a GPU the inner stage exits 2: the outer must write <stage>_s<k>_FAILED.zip with session.log and drop the partial."""
        with tempfile.TemporaryDirectory() as d:
            out, work = Path(d) / "out", Path(d) / "work"
            out.mkdir()
            (out / "smoke_s1_partial.zip").write_bytes(b"stale")
            env = dict(os.environ, STAGE="smoke", CI_OUTPUT_DIR=str(out), CI_WORK_DIR=str(work), BUDGET_HOURS="9",
                       PATH="/usr/bin:/bin:" + str(Path(shutil.which("timeout")).parent))
            env.pop("HARD_STOP", None); env.pop("SESSION_T0", None); env.pop("DICO_INNER", None)
            r = subprocess.run(["bash", str(REPO / "run_kaggle.sh"), "1"], env=env, capture_output=True, text=True, timeout=60)
            self.assertNotEqual(r.returncode, 0)
            zips = sorted(p.name for p in out.glob("*.zip"))
            self.assertEqual(zips, ["smoke_s1_FAILED.zip"], r.stdout + r.stderr)
            self.assertIn("session.log", zipfile.ZipFile(out / "smoke_s1_FAILED.zip").namelist())


if __name__ == "__main__":
    unittest.main()
