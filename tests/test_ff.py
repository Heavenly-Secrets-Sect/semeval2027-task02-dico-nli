"""FINAL-FIT round tests (CPU, seconds, no downloads, no models): frozen config, job plan, ensemble + fallback rule, writer,
organizers' validator, zip layout, test-file discovery, the adapter-save hook position, run_kaggle.sh / manifest wiring.
Tests that need the organizers' evaluation_functions use $DICO_ROOT (run_kaggle.sh passes the cloned task repo) or data/task-repo."""
import ast
import csv
import json
import os
import re
import tempfile
import unittest
import zipfile
from pathlib import Path

from dico_nli.c2_llm_lora import guard
from dico_nli.c3 import plan as c3plan
from dico_nli.ff import ensemble, package, plan, testdata, testtime

REPO = Path(__file__).resolve().parents[1]
CFG = plan.load(REPO / "configs" / "ff_round.json")
TASK_ROOT = Path(os.environ.get("DICO_ROOT", REPO / "data" / "task-repo"))
HAS_SCORER = (TASK_ROOT / "evaluation_functions").is_dir()
C = ensemble.CLASSES


def probs_file(root, comp, t, s, rows):
    ensemble.write_probs(Path(root) / comp / f"track{t}" / f"s{s}.csv", [i for i, _ in rows], [p for _, p in rows])


class Config(unittest.TestCase):
    def test_valid_and_frozen(self):
        self.assertEqual(plan.validate(CFG), [])
        self.assertEqual(CFG["seeds"], [42, 123, 2024, 7, 99])
        self.assertEqual(CFG["systems"]["1"]["members"], ["mdeberta_plain", "qwen7b_lora"])
        self.assertEqual(CFG["systems"]["2"]["members"], ["mdeberta_plain", "qwen7b_lora"])
        self.assertEqual(CFG["systems"]["3"]["members"], ["latxa8b_lora"])
        self.assertEqual(CFG["systems"]["4"]["members"], ["mdeberta_plain"])
        self.assertEqual(CFG["hf_repo"], "kietnt0603/semeval2027-task02-dico-nli-finalfit")

    def test_component_configs_equal_the_cv_arms(self):
        base = json.loads(plan.LLM_BASE.read_text())
        q = plan.llm_cfg(CFG, "qwen7b_lora")
        for k in ("model", "quant", "lr", "epochs", "lora_r", "lora_alpha", "lora_target", "micro_batch", "batch_units",
                  "max_phrase_tokens", "holdout_frac", "holdout_floor_wf1", "warmup", "weight_decay"):
            self.assertEqual(q[k], base[k], k)
        c4 = c3plan.load(REPO / "configs" / "c3r4_round.json")
        st = c3plan.step(c4, "latxa8b_eu_s7s99")
        old = c3plan.llm_cfg(st, st["candidates"][0])
        new = plan.llm_cfg(CFG, "latxa8b_lora")
        for k in set(old) | set(new):
            if k not in ("seeds", "prior_sec_per_row", "mixed_seeds", "candidates", "candidates_note", "sessions", "reference"):
                self.assertEqual(new.get(k), old.get(k), k)
        e = plan.enc_cfg(CFG)
        self.assertEqual((e["model"], e["lr"], e["epochs"], e["max_len"], e["batch_units"]), ("microsoft/mdeberta-v3-base", 2e-5, 4, 64, 16))
        self.assertTrue(e.get("swap_aug", True))

    def test_jobs(self):
        j1, j2 = plan.fit_jobs(CFG, 1), plan.fit_jobs(CFG, 2)
        self.assertEqual(len(j1), 10)
        self.assertEqual(len(j2), 5)
        self.assertEqual(j1[:2], [("qwen7b_lora", 1, 42), ("qwen7b_lora", 2, 42)])  # seed-major
        self.assertEqual({(n, t) for n, t, _ in j2}, {("latxa8b_lora", 3)})
        self.assertEqual(plan.fit_seed(42), 4200)
        enc = plan.test_enc_jobs(CFG, [1, 2, 3, 4])
        self.assertEqual(len(enc), 20)
        self.assertEqual([t for _, t, _ in enc[:5]], [4] * 5)  # Mixed first: both GPU shards get long fits
        self.assertEqual(sum(1 for _, t, _ in enc[0::2] if t == 4), 3)
        self.assertEqual(len(plan.test_llm_jobs(CFG, ["qwen7b_lora", "latxa8b_lora"], [1, 2, 3, 4])), 15)
        self.assertEqual(plan.hf_dir(CFG, "qwen7b_lora", 1, 42), "ffit/qwen7b_lora/track1/s42")

    def test_bad_config_is_rejected(self):
        bad = json.loads(json.dumps(CFG))
        bad["systems"]["3"]["members"] = ["qwen7b_lora"]  # Qwen is not fitted on EU
        bad["seeds"] = [42, 123, 2024]
        errs = plan.validate(bad)
        self.assertTrue(any("track 3" in e for e in errs) and any("seeds" in e for e in errs), errs)


class Ensemble(unittest.TestCase):
    ids = ["a", "b", "c"]

    def _write(self, root, comp, t, seeds, p):
        for s in seeds:
            probs_file(root, comp, t, s, [(i, p) for i in self.ids])

    def test_full_system_is_mean_of_component_means(self):
        with tempfile.TemporaryDirectory() as d:
            for s, p in zip(CFG["seeds"], ([1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0])):
                probs_file(d, "mdeberta_plain", 1, s, [(i, p) for i in self.ids])
            self._write(d, "qwen7b_lora", 1, CFG["seeds"], [0.9, 0.1, 0, 0])
            r = ensemble.combine_track(CFG, [Path(d)], 1, self.ids, log=lambda *a: None)
            self.assertEqual((r["tag"], r["group"]), ("system", ["mdeberta_plain", "qwen7b_lora"]))
            # mdeberta mean = [.2,.8,0,0], qwen [.9,.1,0,0] -> [.55,.45,..] -> BACKWARD (a pooled 10-seed mean would say .2*.5+.9*.5 too)
            self.assertAlmostEqual(r["proba"]["a"][0], 0.55, places=6)
            self.assertEqual(r["labels"]["a"], "BACKWARD_ENTAILMENT")
            self.assertEqual(r["seeds"]["qwen7b_lora"], sorted(CFG["seeds"]))

    def test_fallbacks(self):
        with tempfile.TemporaryDirectory() as d:
            self._write(d, "mdeberta_plain", 1, CFG["seeds"], [0, 0, 1, 0])
            self._write(d, "qwen7b_lora", 1, [42, 123], [1, 0, 0, 0])  # < min_seeds 3
            r = ensemble.combine_track(CFG, [Path(d)], 1, self.ids, log=lambda *a: None)
            self.assertEqual((r["tag"], r["group"]), ("fallback2", ["mdeberta_plain"]))
            self._write(d, "mdeberta_plain", 3, [42, 7, 99], [0, 1, 0, 0])  # Latxa missing -> mDeBERTa EU
            r = ensemble.combine_track(CFG, [Path(d)], 3, self.ids, log=lambda *a: None)
            self.assertEqual((r["tag"], r["group"]), ("fallback1", ["mdeberta_plain"]))
            self.assertIsNone(ensemble.combine_track(CFG, [Path(d)], 4, self.ids, log=lambda *a: None))
            self._write(d, "mdeberta_plain", 4, [42], [0, 0, 0, 1])
            r = ensemble.combine_track(CFG, [Path(d)], 4, self.ids, log=lambda *a: None)
            self.assertEqual(r["tag"], "DEGRADED_system")

    def test_bad_seed_files_are_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            self._write(d, "latxa8b_lora", 3, [42, 123, 2024], [0, 1, 0, 0])
            probs_file(d, "latxa8b_lora", 3, 7, [("a", [0, 1, 0, 0]), ("b", [0, 1, 0, 0])])  # misses id c
            probs_file(d, "latxa8b_lora", 3, 99, [(i, [float("nan"), 0, 0, 0]) for i in self.ids])
            logs = []
            r = ensemble.combine_track(CFG, [Path(d)], 3, self.ids, log=logs.append)
            self.assertEqual(r["seeds"]["latxa8b_lora"], [42, 123, 2024])
            self.assertEqual(len([x for x in logs if x.startswith("DROP")]), 2)

    def test_argmax_tie_first_class_and_duplicate_seed(self):
        self.assertEqual(ensemble.argmax_label([0.4, 0.4, 0.1, 0.1]), C[0])
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            self._write(d1, "mdeberta_plain", 4, [42], [0, 1, 0, 0])
            self._write(d2, "mdeberta_plain", 4, [42], [0, 1, 0, 0])
            with self.assertRaises(ValueError):
                ensemble.combine_track(CFG, [Path(d1), Path(d2)], 4, self.ids, log=lambda *a: None)

    def test_description(self):
        res = {1: dict(group=["mdeberta_plain", "qwen7b_lora"], tag="system", seeds={"mdeberta_plain": [1] * 5, "qwen7b_lora": [1] * 5}),
               3: dict(group=["latxa8b_lora"], tag="system", seeds={"latxa8b_lora": [1] * 5})}
        txt = ensemble.description("Team X", "x@example.org", res)
        for needle in ("Team: Team X", "Contact: x@example.org", "Track 1 (English): equal-weight average of mdeberta_plain + qwen7b_lora",
                       "Track 3 (Basque): latxa8b_lora", "No PhrasIS", "predicted independently", "open-weight"):
            self.assertIn(needle, txt)
        with self.assertRaises(ValueError):
            ensemble.description("Team X", " ", res)


@unittest.skipUnless(HAS_SCORER, "needs the organizers' evaluation_functions (task repo)")
class Validator(unittest.TestCase):
    def test_good_and_bad_files(self):
        with tempfile.TemporaryDirectory() as d:
            ids = ["x1", "x2", "x3"]
            p = ensemble.write_submission(Path(d) / "track1_predictions.csv", ids, {"x1": C[0], "x2": C[1], "x3": C[3]})
            self.assertEqual(p.read_bytes().split(b"\n", 1)[0], b"instance_id,label")
            self.assertEqual(package.check_csv(TASK_ROOT, p, ids=ids)["rows"], 3)
            with self.assertRaises(Exception):
                package.check_csv(TASK_ROOT, p, ids=ids + ["x4"])  # missing prediction
            bom = Path(d) / "track2_predictions.csv"
            bom.write_bytes(b"\xef\xbb\xbf" + p.read_bytes())
            with self.assertRaises(ValueError):
                package.check_csv(TASK_ROOT, bom, ids=ids)
            bad = Path(d) / "track3_predictions.csv"
            bad.write_text("instance_id,label\nx1,ENTAILMENT\nx2,EQUIVALENCE\nx3,EQUIVALENCE\n")
            with self.assertRaises(Exception):
                package.check_csv(TASK_ROOT, bad, ids=ids)

    def test_finalize_end_to_end_on_fake_probabilities(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            ff = work / "ff_test"
            ids = {1: ["e1", "e2"], 3: ["u1", "u2"], 4: ["m1", "m2", "m3"]}
            (ff / "test_ids").mkdir(parents=True)
            for t, v in ids.items():
                (ff / "test_ids" / f"track{t}.txt").write_text("".join(i + "\n" for i in v))
            (ff / "inputs.json").write_text(json.dumps(dict(source="hf", tracks={str(t): {} for t in ids}, missing_tracks=[2])))
            for s in CFG["seeds"]:
                probs_file(ff / "probs", "mdeberta_plain", 1, s, [("e1", [0, 1, 0, 0]), ("e2", [0, 0, 1, 0])])
                probs_file(ff / "probs", "qwen7b_lora", 1, s, [("e1", [0, 1, 0, 0]), ("e2", [0, 0, 0, 1])])
                probs_file(ff / "probs", "latxa8b_lora", 3, s, [("u1", [1, 0, 0, 0]), ("u2", [0, 0, 0, 1])])
                probs_file(ff / "probs", "mdeberta_plain", 4, s, [(i, [0, 0, 0.6, 0.4]) for i in ids[4]])
            rc = testtime.finalize(CFG, TASK_ROOT, work)
            self.assertEqual(rc, 6)  # track 2 missing -> valid files but not the full system
            summ = json.loads((ff / "summary.json").read_text())
            self.assertEqual(summ["n_files"], 3)
            self.assertEqual(summ["tracks"]["3"]["group"], ["latxa8b_lora"])
            self.assertTrue((ff / "description_draft.txt").exists())
            rows = list(csv.reader((ff / "submission" / "track1_predictions.csv").read_text().splitlines()))
            self.assertEqual(rows[0], ["instance_id", "label"])
            self.assertEqual(rows[1], ["e1", "EQUIVALENCE"])
            out = work / "final.zip"
            res = package.final([work], TASK_ROOT, out, "Team X", "x@example.org", CFG)
            self.assertEqual(sorted(res["members"]), ["description.txt", "track1_predictions.csv", "track3_predictions.csv", "track4_predictions.csv"])
            self.assertIn("Contact: x@example.org", zipfile.ZipFile(out).read("description.txt").decode())
            # a session file that disagrees with the local re-ensemble is refused
            (ff / "submission" / "track1_predictions.csv").write_text("instance_id,label\ne1,NEGATIVE_OTHER\ne2,NEGATIVE_OTHER\n")
            with self.assertRaises(ValueError):
                package.final([work], TASK_ROOT, out, "Team X", "x@example.org", CFG)


class Zip(unittest.TestCase):
    def test_root_only_members(self):
        with tempfile.TemporaryDirectory() as d:
            sub = Path(d) / "deep" / "dir"
            sub.mkdir(parents=True)
            f = sub / "track2_predictions.csv"
            f.write_text("instance_id,label\n")
            z = Path(d) / "x.zip"
            self.assertEqual(package.build_zip([f], z), ["track2_predictions.csv"])
            self.assertEqual(package.build_zip([f], z, "d\n"), ["track2_predictions.csv", "description.txt"])
            g = sub / "predictions.csv"
            g.write_text("x")
            with self.assertRaises(ValueError):
                package.build_zip([g], z)


class TestData(unittest.TestCase):
    def _csv(self, p, head, rows):
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="") as fh:
            w = csv.writer(fh); w.writerow(head); w.writerows(rows)

    def test_discovery(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._csv(d / "x" / "dico_nli_test_track1_participant.csv", ["instance_id", "text1_lang", "text2_lang", "text1", "text2", "pair_id"],
                      [["i1", "en", "en", "a b", "c", "P1"], ["i2", "en", "en", "d", "e", "P1"]])
            self._csv(d / "dico_nli_test_track1_submission_template.csv", ["instance_id", "label"], [["i1", "EQUIVALENCE"], ["i2", "EQUIVALENCE"]])
            self._csv(d / "dico_nli_test_track3.csv", ["instance_id", "text1", "text2"], [["u1", "a", "b"]])
            self._csv(d / "README.csv", ["instance_id", "text1", "text2"], [["z", "a", "b"]])  # no track number: ignored
            f = testdata.find_inputs(d)
            self.assertEqual(sorted(f), [1, 3])
            self.assertIsNotNone(f[1]["template"])
            rows = testdata.read_input(f[1]["input"])
            self.assertEqual(set(rows[0]), {"instance_id", "text1", "text2", "text1_lang", "text2_lang"})  # pair_id never read
            self._csv(d / "dup_track3_test.csv", ["instance_id", "text1", "text2"], [["u1", "a", "b"]])
            with self.assertRaises(SystemExit):
                testdata.find_inputs(d)

    def test_template_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._csv(d / "track2_test.csv", ["instance_id", "text1", "text2"], [["s1", "a", "b"]])
            self._csv(d / "track2_template.csv", ["instance_id", "label"], [["s9", "EQUIVALENCE"]])
            with self.assertRaises(SystemExit):
                testdata.find_inputs(d)

    @unittest.skipUnless((TASK_ROOT / "final_data" / "dev").is_dir(), "needs the task data")
    def test_rehearsal_is_blind(self):
        with tempfile.TemporaryDirectory() as d:
            f = testdata.rehearsal_inputs(TASK_ROOT, Path(d))
            rows = testdata.read_input(f[1]["input"])
            self.assertEqual(len(rows), 660)
            head = Path(f[1]["input"]).read_text().splitlines()[0].split(",")
            self.assertNotIn("pair_id", head)
            self.assertNotIn("label", head)
            self.assertTrue(all(r["instance_id"].startswith("t_") for r in rows))


class Hooks(unittest.TestCase):
    def test_on_final_runs_after_the_retry_decision_and_before_the_test_prediction(self):
        calls = []

        class Eng:
            def train(self, fit_rows, cfg, seed, lr_scale, micro):
                calls.append("train"); return dict(loss_first=1.0, loss_last=0.3)

            def proba(self, rows):
                calls.append(f"proba{len(rows)}"); return [[0.7, 0.1, 0.1, 0.1] if i % 2 else [0.1, 0.7, 0.1, 0.1] for i in range(len(rows))]

            def release_adapter(self):
                calls.append("release")

            def recover(self):
                pass
        g = guard.Guarded(lambda c: Eng(), holdout_frac=0.5, floor=0.0)
        g.on_final = lambda eng, info: calls.append("save")
        train = [dict(pair_id=f"p{i}", text1="a", text2="b", label=C[i % 2]) for i in range(100)]
        g(train, [dict(text1="x", text2="y")] * 3, dict(micro_batch=8, lr=1.0), "plain", 0.0, 1, "cuda")
        self.assertEqual(calls[-3:], ["save", "proba3", "release"])
        self.assertLess(calls.index("save"), calls.index("proba3"))

    def test_engine_has_save_load_and_batch1(self):
        src = (REPO / "src" / "dico_nli" / "c2_llm_lora" / "engine.py").read_text()
        fns = {n.name: n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef)}
        self.assertIn("save_adapter", fns)
        self.assertIn("load_adapter", fns)
        self.assertEqual([a.arg for a in fns["proba"].args.args], ["self", "rows", "bs"])
        tt = (REPO / "src" / "dico_nli" / "ff" / "testtime.py").read_text()
        self.assertRegex(tt, r"eng\.proba\(rows, bs=1\)")
        self.assertNotRegex(tt, r"eng\.proba\(rows\)")


class Wiring(unittest.TestCase):
    def test_run_kaggle_stages(self):
        sh = (REPO / "run_kaggle.sh").read_text()
        fit = sh[sh.index("  ff_fit)"):sh.index("  ff_test)")]
        tst = sh[sh.index("  ff_test)"):sh.index("unknown STAGE")]
        self.assertLess(fit.index("--smoke"), fit.index("par dico_nli.ff.run fit"))
        self.assertIn("SELF-SMOKE FAIL ff_fit\" >&2; exit 5", fit)
        self.assertIn("fit-summary", fit)
        for needle in ("test-prepare", "test-llm --component \"$c\" --smoke", "test-enc --session \"$SESSION\" --smoke", "test-validator-smoke",
                       "unset HF_TOKEN", "test-final"):
            self.assertIn(needle, tst)
        self.assertLess(tst.index("test-validator-smoke"), tst.index("unset HF_TOKEN"))
        self.assertIn('-p "$f"', sh)  # unit tests by file path
        self.assertIn("requirements-c3.txt", sh[sh.index("ff_env()"):])

    def test_manifest_is_ff_fit_or_ff_test(self):
        # this file runs as the SELF-SMOKE of both stages: on release day kaggle-run.yml is a copy of configs/kaggle-run.ff_test.yml
        # (possibly edited for the rehearsal source or the CPU fallback), so the active manifest may be either stage
        y = (REPO / "kaggle-run.yml").read_text()
        t = (REPO / "configs" / "kaggle-run.ff_test.yml").read_text()

        def common(m):
            self.assertRegex(m, r"(?m)^budget_hours:\s*11\.5\b")
            self.assertRegex(m, r'(?m)^secrets:\s*\["HF_TOKEN"\]')
            self.assertTrue(1 <= int(re.search(r"(?m)^sessions:\s*(\d+)", m).group(1)) <= 12)
            self.assertNotRegex(m, r"pip install[^\n]*-U")
        if "STAGE=ff_test" in y:
            common(y)
            self.assertNotIn("STAGE=ff_fit", y)
        else:
            self.assertIn("STAGE=ff_fit", y)
            self.assertRegex(y, r"(?m)^sessions:\s*2\b")
            self.assertRegex(y, r"(?m)^accelerator:\s*gpu\b")
            self.assertEqual(int(re.search(r"(?m)^sessions:\s*(\d+)", y).group(1)), len(CFG["fit_sessions"]))
            common(y)
        self.assertIn("STAGE=ff_test", t)
        self.assertRegex(t, r"(?m)^sessions:\s*1\b")
        self.assertRegex(t, r"(?m)^accelerator:\s*gpu\b")
        common(t)

    def test_ff_test_manifest_copy_passes_the_self_smoke_tests(self):
        """Release day: `cp configs/kaggle-run.ff_test.yml kaggle-run.yml` must not break the unit tests ff_test runs as self-smoke."""
        import shutil
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            shutil.copytree(REPO / "tests", d / "tests", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copytree(REPO / "configs", d / "configs")
            shutil.copy2(REPO / "run_kaggle.sh", d / "run_kaggle.sh")
            shutil.copytree(REPO / "src", d / "src", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copy2(REPO / "configs" / "kaggle-run.ff_test.yml", d / "kaggle-run.yml")
            env = dict(os.environ, PYTHONPATH=str(d / "src"), DICO_ROOT=str(TASK_ROOT))
            r = subprocess.run([sys.executable, "-m", "unittest", "-q", "test_ff.Wiring.test_manifest_is_ff_fit_or_ff_test"],
                               cwd=d / "tests", env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
