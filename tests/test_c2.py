"""C2 logic tests: pure Python/numpy, no torch, no downloads, no model."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dico_nli.analysis import c2_decide as dec
from dico_nli.c2_llm_lora import guard, plan, prompt
from dico_nli.c2_llm_lora import run as c2run
from dico_nli.c1 import run as c1run

CFG = json.loads(c2run.DEFAULT_CONFIG.read_text())


def rows(n_pairs=100):
    out = []
    for i in range(n_pairs):
        out += [dict(pair_id=f"p{i}", text1="a", text2="b", label="FORWARD_ENTAILMENT"), dict(pair_id=f"p{i}", text1="b", text2="a", label="BACKWARD_ENTAILMENT")]
    return out


class Config(unittest.TestCase):
    def test_seeds_and_sessions(self):
        self.assertEqual(CFG["seeds"], [42, 123, 2024])
        self.assertEqual({int(k): v["tracks"] for k, v in CFG["sessions"].items()}, {1: [1], 2: [2], 3: [3]})
        self.assertEqual(c2run.session_tracks(CFG, 3), [3])
        with self.assertRaises(SystemExit):
            c2run.session_tracks(CFG, 4)
        self.assertEqual(CFG["candidates"][0]["model"], CFG["model"])
        self.assertEqual(CFG["batch_units"] % CFG["micro_batch"], 0)

    def test_same_protocol_as_c1(self):
        c1 = json.loads(c1run.DEFAULT_CONFIG.read_text())
        self.assertEqual(CFG["folds"], c1["folds"])
        self.assertEqual(c1["seeds"], CFG["seeds"])

    def test_jobs_seed_major_and_shards_partition(self):
        jobs = c1run.list_jobs(["llm_lora"], [1], CFG["seeds"], [42], 5, True, order="seed")
        self.assertEqual(len(jobs), 18)
        self.assertEqual([j[1] for j in jobs[:6]], [42] * 6)
        self.assertEqual(sorted(map(str, jobs[0::2] + jobs[1::2])), sorted(map(str, jobs)))


class Prompt(unittest.TestCase):
    def test_depends_on_phrases_only_and_is_directional(self):
        a = prompt.build_user("big dog", "dog")
        self.assertEqual(a, prompt.build_user("big dog", "dog", "en", "en"))  # languages ignored unless asked
        self.assertNotEqual(a, prompt.build_user("dog", "big dog"))
        self.assertIn("English", prompt.build_user("x", "y", "en", "en", with_lang=True))

    def test_letters_match_classes(self):
        self.assertEqual(prompt.CLASSES, sorted(prompt.CLASSES))
        self.assertEqual(prompt.CLASSES[0], "BACKWARD_ENTAILMENT")
        for letter, cls in zip(prompt.LETTERS, prompt.CLASSES):  # SYSTEM text pairs each letter with its class name
            self.assertIn(f"{letter} = ", prompt.SYSTEM)
            self.assertIn(f"({cls})", prompt.SYSTEM)

    def test_clip_phrase(self):
        enc = lambda s: s.split()
        self.assertEqual(prompt.clip_phrase(enc, "a b c", 5), "a b c")
        self.assertLess(len(prompt.clip_phrase(enc, "a " * 100, 10)), 40)


class Guard(unittest.TestCase):
    def test_holdout_keeps_pairs_together_and_is_small(self):
        fit, val = guard.split_holdout(rows(), 0.04, 1)
        self.assertEqual(len(val), 8)
        self.assertFalse({r["pair_id"] for r in fit} & {r["pair_id"] for r in val})
        self.assertEqual(len(fit) + len(val), 200)
        self.assertEqual(guard.split_holdout(rows(), 0.04, 1)[1], val)  # deterministic

    def test_verdict(self):
        gold = guard.CLASSES * 20
        good = np.eye(4)[np.arange(80) % 4]
        self.assertFalse(guard.verdict(good, gold)["bad"])
        self.assertTrue(guard.verdict(np.tile([1.0, 0, 0, 0], (80, 1)), gold)["bad"])  # one class
        self.assertTrue(guard.verdict(np.full((80, 4), np.nan), gold)["bad"])  # non-finite
        self.assertFalse(guard.verdict(np.tile([1.0, 0, 0, 0], (10, 1)), gold[:10])["bad"])  # too few rows to judge
        self.assertAlmostEqual(guard.weighted_f1(["a", "b"], ["a", "b"]), 1.0)

    def engine(self, scripts):
        calls = {"train": [], "proba": 0, "release": 0}

        class E:
            def __init__(s):
                s.last = None

            def train(s, fit, cfg, seed, lr_scale, micro):
                calls["train"].append((lr_scale, seed, micro, len(fit)))
                s.last = scripts.pop(0)
                if isinstance(s.last, Exception):
                    raise s.last
                return dict(steps=1)

            def proba(s, r):
                calls["proba"] += 1
                good = np.eye(4)[np.arange(len(r)) % 4]
                return np.tile([1.0, 0, 0, 0], (len(r), 1)) if s.last == "collapse" else good

            def release_adapter(s): calls["release"] += 1
            def recover(s): calls["release"] += 1
        return E, calls

    def test_retry_only_on_heldout_failure_then_test_predicted_once(self):
        E, calls = self.engine(["collapse", "ok"])
        g = guard.Guarded(lambda cfg: E(), holdout_frac=0.1)
        tr = rows(300)
        for i, r in enumerate(tr):
            r["label"] = guard.CLASSES[i % 4]  # balanced held-out labels
        test = [dict(text1="x", text2="y")] * 7
        out = g(tr, test, dict(lr=2e-4, micro_batch=8), "plain", 0.0, 5, "cuda")
        self.assertEqual(len(out), 7)
        self.assertEqual([c[0] for c in calls["train"]], [1.0, 0.5])
        self.assertEqual(calls["train"][1][1], 5 + 7919)
        self.assertTrue(g.last_info["retried"] and not g.last_info["val_failed"])
        # 2 val checks + exactly one proba() on the test rows
        self.assertEqual(calls["proba"], 3)

    def test_no_retry_when_fit_is_fine_and_failed_flag_when_retry_also_fails(self):
        E, calls = self.engine(["ok"])
        g = guard.Guarded(lambda cfg: E(), holdout_frac=0.1)
        tr = rows(300)
        for i, r in enumerate(tr):
            r["label"] = guard.CLASSES[i % 4]
        g(tr, [dict(text1="x", text2="y")] * 3, dict(lr=1, micro_batch=8), "plain", 0.0, 1, "cuda")
        self.assertEqual(len(calls["train"]), 1)
        E, calls = self.engine(["collapse", "collapse"])
        g = guard.Guarded(lambda cfg: E(), holdout_frac=0.1)
        with self.assertRaises(guard.TrainingFailed):  # C3-r2 hardening: FAILED_TRAINING is not a result
            g(tr, [dict(text1="x", text2="y")] * 3, dict(lr=1, micro_batch=8), "plain", 0.0, 1, "cuda")
        self.assertEqual(len(calls["train"]), 2)
        self.assertEqual(calls["proba"], 2)  # the evaluated rows were never predicted

    def test_loss_not_falling_triggers_retry(self):
        self.assertFalse(guard.loss_ok(dict(loss_first=1.4, loss_last=1.3)))
        self.assertFalse(guard.loss_ok(dict(loss_first=1.4, loss_last=float("nan"))))
        self.assertTrue(guard.loss_ok(dict(loss_first=1.4, loss_last=0.5)))
        self.assertTrue(guard.loss_ok(dict(steps=2)))

    def test_oom_halves_micro_batch_and_persists(self):
        E, calls = self.engine([RuntimeError("CUDA out of memory"), "ok", "ok"])
        g = guard.Guarded(lambda cfg: E(), holdout_frac=0.1)
        tr = rows(300)
        for i, r in enumerate(tr):
            r["label"] = guard.CLASSES[i % 4]
        g(tr, [dict(text1="x", text2="y")] * 3, dict(lr=1, micro_batch=8), "plain", 0.0, 1, "cuda")
        self.assertEqual([c[2] for c in calls["train"]], [8, 4])
        g(tr, [dict(text1="x", text2="y")] * 3, dict(lr=1, micro_batch=8), "plain", 0.0, 2, "cuda")
        self.assertEqual(calls["train"][-1][2], 4)

    def test_other_errors_propagate_and_smoke_skips_holdout(self):
        E, calls = self.engine([ValueError("boom")])
        with self.assertRaises(ValueError):
            guard.Guarded(lambda cfg: E())(rows(10), [], dict(lr=1, micro_batch=8), "plain", 0.0, 1, "cuda")
        E, calls = self.engine(["collapse"])
        g = guard.Guarded(lambda cfg: E())
        g(rows(300), [dict(text1="x", text2="y")] * 3, dict(lr=1, micro_batch=8), "plain", 0.0, 1, "cuda", max_steps=2)
        self.assertEqual(len(calls["train"]), 1)
        self.assertEqual(calls["train"][0][3], 600)  # smoke: no holdout


class Plan(unittest.TestCase):
    def test_memory_fits_a_t4(self):
        p = plan.lora_params_m()
        self.assertAlmostEqual(p, 40.4, delta=0.5)
        total = plan.weights_gb(7.6, 0.545) + plan.lora_gb(p) + plan.activations_gb(8, 160) + 0.6  # + CUDA context
        self.assertLess(total, 11.0)
        self.assertGreater(total, 6.0)

    def test_steps_and_hours(self):
        self.assertEqual(plan.steps_per_job(1714, 2, 8, 2), 216)
        s = plan.job_seconds(1714, 2, 160, 700, 740)
        self.assertTrue(600 < s < 1100, s)
        h = plan.session_hours(18, s, 2)
        self.assertTrue(2.5 < h["wall_h"] < 4.5, h)


def write_job(d: Path, track, seed, fold, wf, hc, model="m"):
    p = d / "jobs" / "llm_lora" / f"t{track}_s{seed}_f{fold}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(arm="llm_lora", track=track, seed=seed, fold=fold, scores=dict(weighted_f1=wf, hard_cons=hc, soft_cons=.8), seconds=600, model=model,
                                 train_tok_per_s=700, peak_mem_gb=9.0, micro_batch=8)))


def write_runs(path: Path, base_wf, base_hc):
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow("run_id,date,commit,cycle,variant,seed,split,fold,metric,value,gpu_hours,notes,data_hash".split(","))
        for t in (1, 2, 3):
            for k, s in enumerate((42, 123, 2024, 7, 99)):
                for m, v in (("weighted_f1", base_wf), ("hard_cons", base_hc)):
                    w.writerow(["x", "d", "c", "C1b", f"c1b_mdeberta_plain_l0@track{t}", s, "cv5_grouped_train+dev", "mean", m, v + 0.01 * (k - 2) * 0.5, 0, "", ""])


class Decide(unittest.TestCase):
    def setup(self, d: Path, gain_wf, gain_hc, folds=5):
        for t in (1, 2, 3):
            for s in (42, 123, 2024):
                for f in range(folds):
                    write_job(d, t, s, f, 0.75 + gain_wf, 0.70 + gain_hc)
        write_runs(d / "runs.csv", 0.75, 0.70)

    def run_dec(self, gain_wf, gain_hc, folds=5):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t); self.setup(d, gain_wf, gain_hc, folds)
            cv, dev, models = dec.llm_seed_scores([d])
            return dec.decide(cv, dec.reference_scores(d / "runs.csv", "c1b_mdeberta_plain_l0"))

    def test_beats_on_both_continues(self):
        r = self.run_dec(0.05, 0.05)  # reference seed SD is ~0.007 here
        self.assertTrue(r["promote_llm"], r)

    def test_beats_one_metric_only_parks(self):
        r = self.run_dec(0.05, 0.0)
        self.assertFalse(r["promote_llm"])
        self.assertIn("PARK", r["decision"])

    def test_within_one_sd_parks(self):
        self.assertFalse(self.run_dec(0.002, 0.002)["promote_llm"])

    def test_incomplete_gives_no_decision(self):
        r = self.run_dec(0.05, 0.05, folds=4)
        self.assertFalse(r["complete"])
        self.assertTrue(r["decision"].startswith("INCOMPLETE"))
        self.assertNotIn("promote_llm", r)

    def test_job_extras(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t); write_job(d, 1, 42, 0, .7, .6)
            ex = c2run.job_extras(d)
            self.assertEqual((ex["n_jobs"], ex["retried"], ex["val_failed"], ex["min_micro_batch"]), (1, 0, 0, 8))


if __name__ == "__main__":
    unittest.main()
