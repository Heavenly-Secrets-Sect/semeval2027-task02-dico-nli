"""C3 round 4 tests (CPU, seconds, no downloads): config (P3 Latxa EU seeds 7/99, Qwen-14B EN seeds 123/2024, Mistral ES fold
rerun under the amended held-out floor), the targeted-rerun job filter, the guard floor scope, the P3 offline options and the
deadline-cut step being reported as incomplete."""
import json
import unittest
from pathlib import Path

from dico_nli.analysis import c3_offline
from dico_nli.c1 import run as c1run
from dico_nli.c2_llm_lora import guard
from dico_nli.c3 import llm, plan

REPO = Path(__file__).resolve().parents[1]
CFG4 = plan.load(REPO / "configs" / "c3r4_round.json")
CFG3 = plan.load(REPO / "configs" / "c3r2_round.json")  # the config c3-r3 ran
BASE = json.loads(plan.LLM_BASE.read_text())
RUN_LINE_CFG = "configs/c3r4_round.json"


class Config(unittest.TestCase):
    def test_valid_three_sessions_each_within_planned_wall(self):
        self.assertEqual(plan.validate(CFG4), [])
        self.assertEqual(sorted(CFG4["sessions"], key=int), ["1", "2", "3"])
        steps = [s for k in CFG4["sessions"] for s in CFG4["sessions"][k]["steps"]]
        self.assertEqual(sorted(steps), sorted(CFG4["steps"]))
        for k, s in CFG4["sessions"].items():
            self.assertLessEqual(s["est_gpu_h"] / 2 + 0.8, 8.5, f"session {k} over 8.5 h planned wall")

    def test_p3_latxa_is_identical_to_the_c3r3_arm(self):
        new, old = plan.step(CFG4, "latxa8b_eu_s7s99"), plan.step(CFG3, "latxa8b_eu")
        self.assertEqual((new["tracks"], new["seeds"]), ([3], [7, 99]))
        self.assertEqual(old["seeds"], [42, 123, 2024])
        cn, co = new["candidates"][0], old["candidates"][0]
        self.assertEqual((cn["arm_id"], cn["model"], cn["quant"]), (co["arm_id"], co["model"], co["quant"]))
        a, b = plan.llm_cfg(new, cn), plan.llm_cfg(old, co)
        for k in set(a) | set(b):
            if k not in ("seeds", "prior_sec_per_row"):
                self.assertEqual(a.get(k), b.get(k), k)
        self.assertEqual(a["holdout_floor_wf1"], 0.35)  # the amendment does NOT apply to P3 (comparability with seeds 42/123/2024)
        self.assertNotIn("only", new)

    def test_qwen14b_identical_to_c3r3_except_seeds_and_fit_check(self):
        new, old = plan.step(CFG4, "qwen14b_en_s123s2024"), plan.step(CFG3, "qwen14b_en")
        self.assertEqual((new["tracks"], new["seeds"], old["seeds"]), ([1], [123, 2024], [42]))
        self.assertFalse(new.get("fit_check"))
        a, b = plan.llm_cfg(new, new["candidates"][0]), plan.llm_cfg(old, old["candidates"][0])
        for k in set(a) | set(b):
            if k not in ("seeds", "prior_sec_per_row"):
                self.assertEqual(a.get(k), b.get(k), k)
        self.assertEqual(new["candidates"][0]["arm_id"], "qwen14b_lora")
        self.assertEqual(llm.n_jobs(new), 12)

    def test_mistral_rerun_names_exactly_the_four_underfit_folds_with_the_new_floor(self):
        st = plan.step(CFG4, "mistral7b_es_f60")
        self.assertEqual(sorted(st["only"]), sorted(["t2_s42_f0", "t2_s42_f3", "t2_s123_f2", "t2_s123_f4"]))
        self.assertEqual(llm.n_jobs(st), 4)
        c = st["candidates"][0]
        self.assertEqual((c["arm_id"], c["model"]), ("mistral7b_lora_f60", "mistralai/Mistral-7B-Instruct-v0.3"))
        cfg = plan.llm_cfg(st, c)
        self.assertEqual(cfg["holdout_floor_wf1"], 0.60)
        old = plan.llm_cfg(plan.step(CFG3, "mistral7b_es"), plan.step(CFG3, "mistral7b_es")["candidates"][0])
        for k in set(cfg) | set(old):
            if k not in ("seeds", "prior_sec_per_row", "holdout_floor_wf1"):
                self.assertEqual(cfg.get(k), old.get(k), k)
        self.assertEqual(BASE["holdout_floor_wf1"], 0.35)  # base config and guard default unchanged for every other run
        self.assertEqual(guard.Guarded(lambda c: None).floor, 0.35)

    def test_no_fallbacks_and_full_ids(self):
        for name in CFG4["steps"]:
            st = plan.step(CFG4, name)
            self.assertEqual(st["kind"], "llm")
            self.assertEqual(len(st["candidates"]), 1)
            self.assertFalse(st.get("skip_ok"))
            self.assertIn("/", st["candidates"][0]["model"])

    def test_bad_only_entries_are_rejected(self):
        bad = json.loads(json.dumps(CFG4))
        bad["steps"]["mistral7b_es_f60"]["only"] = ["t2_s7_f0", "t1_s42_f0", "t2_s42_f9"]
        errs = plan.validate(bad)
        self.assertEqual(len([e for e in errs if "only" in e]), 3, errs)


class Rerun(unittest.TestCase):
    def test_select_jobs_filters_and_keeps_order(self):
        jobs = c1run.list_jobs(["m"], [2], [42, 123], [42], 5, True, "seed")
        self.assertEqual(len(jobs), 12)
        sel = c1run.select_jobs(jobs, ["t2_s123_f4", "t2_s42_f0", "t2_s42_f3", "t2_s123_f2"])
        self.assertEqual([(t, s, f) for t, s, f, _ in sel], [(2, 42, 0), (2, 42, 3), (2, 123, 2), (2, 123, 4)])
        self.assertEqual(c1run.select_jobs(jobs, None), jobs)
        self.assertEqual(c1run.select_jobs(jobs, []), jobs)
        self.assertEqual(sel[0::2] + sel[1::2], [sel[0], sel[2], sel[1], sel[3]])  # 2 per GPU

    def test_self_smoke_checks_the_only_selection(self):
        st = plan.step(CFG4, "mistral7b_es_f60")
        self.assertEqual(len(llm.check_only(st)), 4)
        self.assertEqual(llm.check_only(plan.step(CFG4, "latxa8b_eu_s7s99")), [])
        bad = dict(st, only=["t2_s42_f0", "t2_s7_f1"])
        with self.assertRaises(SystemExit):
            llm.check_only(bad)

    def test_floor_60_catches_the_c3r3_underfit_values_only(self):
        # held-out TRAINING-slice wF1 of the 18 c3-r3 mistral7b_es fits (job jsons, runs_inbox c3-r3-s8-13/s8)
        under, ok = [0.4095, 0.5774, 0.5567, 0.4374], [0.7655, 0.7438, 0.6909, 0.7872, 0.845, 0.7969, 0.776, 0.7638, 0.7328, 0.7145, 0.7291, 0.7744, 0.8379, 0.8335]
        self.assertTrue(all(v < 0.60 for v in under) and all(v >= 0.69 for v in ok))
        self.assertTrue(all(v >= 0.35 for v in under))  # why the c3-r3 guard let them through

    def test_run_kaggle_marks_a_deadline_cut_step_incomplete(self):
        sh = (REPO / "run_kaggle.sh").read_text()
        self.assertIn("STOPPED_AT_DEADLINE.txt", sh)
        self.assertRegex(sh, r"STOPPED_AT_DEADLINE\.txt\" \]; then\n.*RC=1")

    def test_manifest_points_to_c3r4(self):
        y = (REPO / "kaggle-run.yml").read_text()
        if "STAGE=c3_round" not in y:
            self.skipTest("kaggle-run.yml now runs the final-fit round (tests/test_ff.py)")
        self.assertRegex(y, r"(?m)^sessions:\s*3\b")
        self.assertIn(f"C3_CONFIG={RUN_LINE_CFG}", y)
        self.assertRegex(y, r"(?m)^budget_hours:\s*11\.5\b")
        self.assertNotRegex(y, r"pip install[^\n]*-U")


class OfflineP3(unittest.TestCase):
    def test_hybrid_rule_on_eu_only(self):
        cv = {k: {"track3": {"weighted_f1": [w, 0], "hard_cons": [0.7, 0]}} for k, w in (("mdeberta", 0.70), ("llm", 0.79))}
        self.assertEqual(c3_offline.hybrid_rule(cv, [3]), {"track3": "llm"})

    def test_find_uses_the_given_arm(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "oof" / "latxa8b_lora" / "track3"
            p.mkdir(parents=True)
            (p / "s7_f0.csv").write_text("x")
            self.assertEqual(c3_offline.find([Path(d)], "latxa8b_lora", 3, "s7_f0.csv"), p / "s7_f0.csv")
            with self.assertRaises(FileNotFoundError):
                c3_offline.find([Path(d)], "llm_lora", 3, "s7_f0.csv")


if __name__ == "__main__":
    unittest.main()
