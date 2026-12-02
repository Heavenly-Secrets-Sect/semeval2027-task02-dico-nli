"""C1b logic tests: pure Python/numpy, no downloads (tiny synthetic data)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dico_nli.analysis import paired_dev as pd
from dico_nli.c1 import run as c1run
from dico_nli.c1b import models
from dico_nli.c1b.check_smoke import check
from dico_nli.c1b.run import RobustFitter

CFG = json.loads((Path(__file__).resolve().parents[1] / "configs" / "c1b_encoders.json").read_text())


class Config(unittest.TestCase):
    def test_five_seeds_and_plain_only(self):
        self.assertEqual(CFG["seeds"], [42, 123, 2024, 7, 99])
        self.assertEqual(CFG["lambdas"], [0.0])

    def test_sessions_cover_all_models_once(self):
        used = [m for s in CFG["sessions"].values() for m in s["models"]]
        self.assertEqual(sorted(used), sorted(CFG["models"]))
        self.assertEqual(len(CFG["sessions"]), 3)

    def test_merge_cfg(self):
        c = models.merge_cfg(CFG, "e5_large")
        self.assertEqual((c["lr"], c["head_lr"], c["pool"]), (1e-5, 1e-5, "mean"))
        self.assertNotIn("models", c)
        self.assertEqual(models.merge_cfg(CFG, "mdeberta")["lr"], 2e-5)  # same as C1
        c1 = json.loads(c1run.DEFAULT_CONFIG.read_text())
        for k in ("lr", "epochs", "batch_units", "max_len", "warmup", "weight_decay", "folds"):
            self.assertEqual(models.merge_cfg(CFG, "mdeberta")[k], c1[k], k)

    def test_resolve_falls_back(self):
        mc = CFG["models"]["berteus_eu"]
        r = models.resolve_model(mc, check=lambda m: (_ for _ in ()).throw(OSError("offline")))
        self.assertTrue(r["fallback_used"] and r["skip"])
        self.assertEqual(r["model"], mc["fallback"])
        self.assertEqual(len(r["tried"]), len(mc["candidates"]))
        r = models.resolve_model(CFG["models"]["xlmr_large"], check=lambda m: m == "xlm-roberta-large")
        self.assertEqual(r["model"], "xlm-roberta-large")
        self.assertFalse(r["fallback_used"])

    def test_session_plan(self):
        self.assertEqual(models.session_plan(CFG, 1)["models"], ["xlmr_large"])
        with self.assertRaises(SystemExit):
            models.session_plan(CFG, 9)


class Jobs(unittest.TestCase):
    def test_seed_major_order_mixed_last_and_shards_partition(self):
        jobs = c1run.list_jobs(["plain_l0"], [1, 2, 3, 4], CFG["seeds"], [42], 5, True, order="seed")
        self.assertEqual(len(jobs), 3 * 5 * 6 + 6)
        self.assertEqual([j[1] for j in jobs[:18]], [42] * 18)  # first seed completes before the next starts
        self.assertTrue(all(j[0] == 4 for j in jobs[-6:]))
        self.assertEqual(len(set(map(str, jobs))), len(jobs))
        self.assertEqual(sorted(map(str, jobs[0::2] + jobs[1::2])), sorted(map(str, jobs)))

    def test_folds_keep_pair_and_reverse_together(self):
        from dico_nli.evalutil import grouped_folds
        rows = [dict(pair_id=f"p{i // 2}") for i in range(40)]  # an instance and its reverse share pair_id
        for s in CFG["seeds"]:
            folds = grouped_folds([r["pair_id"] for r in rows], 5, s)
            for a in range(0, 40, 2):
                where = [k for k, f in enumerate(folds) if rows[a]["pair_id"] in f]
                self.assertEqual(len(where), 1)


class Robust(unittest.TestCase):
    rows = [dict(instance_id=str(i)) for i in range(60)]

    def test_oom_escalates_memory_level(self):
        calls = []

        def inner(train, test, cfg, arm, lam, seed, device, max_steps=None):
            calls.append((cfg.get("grad_ckpt"), cfg.get("freeze_embeddings")))
            if len(calls) < 3:
                raise RuntimeError("CUDA out of memory")
            return np.eye(4)[np.arange(len(test)) % 4]
        f = RobustFitter(inner)
        f(None, self.rows, dict(lr=1e-5), "plain", 0.0, 1, "cuda")
        self.assertEqual(calls, [(None, None), (True, None), (True, True)])
        self.assertEqual(f.last_info["mem_level"], 2)

    def test_non_oom_error_propagates(self):
        def inner(*a, **k):
            raise ValueError("boom")
        with self.assertRaises(ValueError):
            RobustFitter(inner)(None, self.rows, dict(lr=1e-5), "plain", 0.0, 1, "cuda")

    def test_collapse_retries_once_at_half_lr(self):
        seen = []

        def inner(train, test, cfg, arm, lam, seed, device, max_steps=None):
            seen.append((cfg["lr"], seed))
            return np.tile([1.0, 0, 0, 0], (len(test), 1)) if len(seen) == 1 else np.eye(4)[np.arange(len(test)) % 4]
        f = RobustFitter(inner)
        f(None, self.rows, dict(lr=1e-5), "plain", 0.0, 5, "cuda")
        self.assertEqual(len(seen), 2)
        self.assertAlmostEqual(seen[1][0], 5e-6)
        self.assertTrue(f.last_info["collapse_retry"] and not f.last_info["collapsed"])

    def test_no_collapse_check_in_smoke(self):
        n = []
        f = RobustFitter(lambda *a, **k: (n.append(1), np.tile([1.0, 0, 0, 0], (60, 1)))[1])
        f(None, self.rows, dict(lr=1e-5), "plain", 0.0, 5, "cuda", max_steps=2)
        self.assertEqual(len(n), 1)


class DeadlineAndSmoke(unittest.TestCase):
    def test_smoke_checker(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.assertTrue(check(d))
            (d / "jobs" / "plain_l0").mkdir(parents=True); (d / "oof" / "plain_l0" / "track1").mkdir(parents=True)
            (d / "jobs" / "plain_l0" / "t1_s42_f0.json").write_text(json.dumps(dict(scores=dict(weighted_f1=.2, hard_cons=0., soft_cons=1.))))
            (d / "oof" / "plain_l0" / "track1" / "s42_f0.csv").write_text(
                "instance_id,label,p_BACKWARD_ENTAILMENT,p_EQUIVALENCE,p_FORWARD_ENTAILMENT,p_NEGATIVE_OTHER\nx,EQUIVALENCE,.1,.7,.1,.1\n")
            self.assertEqual(check(d), [])


def synth(n_pairs=30, seed=0):
    rng = np.random.default_rng(seed)
    rows, lab = [], rng.integers(0, 3, n_pairs)
    rev = {0: 0, 1: 2, 2: 1}
    for i, l in enumerate(lab):
        a, b = f"p{i}-a", f"p{i}-b"
        rows.append(dict(instance_id=a, pair_id=f"p{i}", reverse_pair_id=b, label=pd.LABELS[l]))
        rows.append(dict(instance_id=b, pair_id=f"p{i}", reverse_pair_id=a, label=pd.LABELS[rev[l]]))
    return rows


class Paired(unittest.TestCase):
    def test_metrics_perfect_and_known(self):
        ids, gold, cl, p1, p2, ncl = pd.build_reference(synth())
        self.assertEqual(len(p1), 30)
        w, pw = np.ones(len(gold)), np.ones(len(p1))
        self.assertEqual(pd.metrics_weighted(gold, gold, w, p1, p2, pw)[1], 1.0)
        self.assertAlmostEqual(pd.metrics_weighted(gold, gold, w, p1, p2, pw)[0], 1.0)
        bad = gold.copy(); bad[0] = (bad[0] + 1) % 4  # one wrong instance breaks exactly one pair
        wf1, hard = pd.metrics_weighted(gold, bad, w, p1, p2, pw)
        self.assertAlmostEqual(hard, 29 / 30)
        self.assertLess(wf1, 1.0)

    def test_weighted_f1_matches_sklearn(self):
        from sklearn.metrics import f1_score
        ids, gold, cl, p1, p2, ncl = pd.build_reference(synth(40, 1))
        pred = np.random.default_rng(2).integers(0, 4, len(gold))
        wf1, _ = pd.metrics_weighted(gold, pred, np.ones(len(gold)), p1, p2, np.ones(len(p1)))
        self.assertAlmostEqual(wf1, f1_score(gold, pred, average="weighted", labels=range(4), zero_division=0), places=6)

    def test_bootstrap_detects_better_model(self):
        ids, gold, cl, p1, p2, ncl = pd.build_reference(synth(60, 3))
        rng = np.random.default_rng(4)
        good = [np.where(rng.random(len(gold)) < .9, gold, (gold + 1) % 4) for _ in range(3)]
        poor = [np.where(rng.random(len(gold)) < .5, gold, (gold + 1) % 4) for _ in range(3)]
        r = pd.paired_bootstrap(gold, cl, p1, p2, ncl, good, poor, B=200)
        self.assertGreater(r["ci_wF1"][0], 0); self.assertGreater(r["ci_HardCons"][0], 0)
        r0 = pd.paired_bootstrap(gold, cl, p1, p2, ncl, good, good, B=50)
        self.assertAlmostEqual(r0["diff_wF1"], 0.0); self.assertAlmostEqual(r0["ci_wF1"][1], 0.0)

    def test_sign_flip(self):
        self.assertAlmostEqual(pd.sign_flip_p([1, 1, 1, 1, 1]), 2 / 32)
        self.assertEqual(pd.sign_flip_p([0, 0]), 1.0)

    def _cv(self, w, h, sd=0.0):
        seeds = [42, 123, 2024, 7, 99]
        cv = {t: {s: dict(weighted_f1=w + sd * i, hard_cons=h + sd * i, soft_cons=1.) for i, s in enumerate(seeds)} for t in pd.MONO}
        return dict(cv=cv, dev={}, folds={t: {s: 5 for s in seeds} for t in pd.MONO})

    def test_kill_rule(self):
        ref = self._cv(.75, .70, sd=.01)  # seed SD about .0158
        up = self._cv(.80, .75, sd=.01)   # +.05 > 1 SD on both
        flat = self._cv(.76, .75, sd=.01)  # +.01 < 1 SD on wF1
        self.assertTrue(pd.compare_cv(ref, up)["beats_ref_by_1sd_on_both"])
        self.assertFalse(pd.compare_cv(ref, flat)["beats_ref_by_1sd_on_both"])

    def test_incomplete_seed_is_excluded(self):
        a = self._cv(.75, .7); a["folds"][1][42] = 3
        self.assertNotIn(42, pd.seed_series(a, "weighted_f1"))


if __name__ == "__main__":
    unittest.main()
