"""C3 logic tests: plan/config, encoder guard, test pipeline, ICL exemplars and job lists, LLM fit check. CPU, tiny models, seconds."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import BertConfig, BertModel

from dico_nli.c1 import run as c1run
from dico_nli.c3 import enc, final, icl, llm, plan

CFG = plan.load()
LABELS = ["BACKWARD_ENTAILMENT", "EQUIVALENCE", "FORWARD_ENTAILMENT", "NEGATIVE_OTHER"]


class FakeTok:
    """Word-hash tokenizer with the HF call signature used by c1.run (pairs, padding, attention mask, token types)."""

    def __call__(self, a, b, padding=True, truncation=True, max_length=64, return_tensors="pt"):
        seqs = [[1] + [3 + hash(w) % 40 for w in x.split()] + [2] + [3 + hash(w) % 40 for w in y.split()] + [2] for x, y in zip(a, b)]
        seqs = [s[:max_length] for s in seqs]
        L = max(len(s) for s in seqs)
        ids = torch.tensor([s + [0] * (L - len(s)) for s in seqs])
        return {"input_ids": ids, "attention_mask": (ids != 0).long(), "token_type_ids": torch.zeros_like(ids)}


def tiny_encoder():
    torch.manual_seed(0)
    return BertModel(BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32))


def rows(n_pairs=12):
    out = []
    for i in range(n_pairs):
        lab = LABELS[i % 4]
        rev = {"FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT", "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT"}.get(lab, lab)
        out.append(dict(instance_id=f"i{i}a", pair_id=f"p{i}", text1=f"w{i} big dog", text2=f"w{i} dog", text1_lang="en", text2_lang="en", label=lab))
        if lab != "NEGATIVE_OTHER":
            out.append(dict(instance_id=f"i{i}b", pair_id=f"p{i}", text1=f"w{i} dog", text2=f"w{i} big dog", text1_lang="en", text2_lang="en", label=rev))
    return out


ENC_CFG = dict(model="tiny", lr=1e-3, head_lr=1e-3, epochs=2, batch_units=4, max_len=32, warmup=0.1, weight_decay=0.0)


class Plan(unittest.TestCase):
    def test_config_valid_and_sessions_cover_the_brief(self):
        self.assertEqual(plan.validate(CFG), [])
        steps = [s for k in sorted(CFG["sessions"], key=int) for s in plan.session_steps(CFG, int(k))]
        self.assertEqual(sorted(steps), sorted(CFG["steps"]))  # every step runs in exactly one session
        self.assertEqual(len(steps), len(set(steps)))
        self.assertEqual(plan.step(CFG, "anti_s7s99")["seeds"], [7, 99])
        self.assertEqual(plan.step(CFG, "anti_s7s99")["arm"], "anti")
        self.assertEqual(plan.step(CFG, "qwen14b_en")["seeds"], [42])
        self.assertEqual(plan.step(CFG, "xlmr_retune")["tracks"], [1, 2, 3, 4])
        self.assertEqual(plan.step(CFG, "eu_llm")["tracks"], [3])
        self.assertEqual(plan.step(CFG, "icl_fs4")["k"], 4)
        for name in CFG["steps"]:
            self.assertGreater(plan.step(CFG, name).get("prior_sec_per_row", 1) or max(c.get("prior_sec_per_row", 0) for c in plan.step(CFG, name).get("candidates", [{}])), 0)
        with self.assertRaises(SystemExit):
            plan.session_steps(CFG, 99)

    def test_session_hours_within_brief(self):
        for k, s in CFG["sessions"].items():
            self.assertLessEqual(s["est_gpu_h"] / 2 + 0.6, 7.0, f"session {k} plans more than ~7 h of wall work")

    def test_configs_merge(self):
        c = plan.enc_cfg(plan.step(CFG, "xlmr_retune"))
        self.assertEqual((c["lr"], c["head_lr"], c["warmup"], c["model"]), (5e-6, 5e-6, 0.2, "FacebookAI/xlm-roberta-large"))
        self.assertEqual(plan.enc_cfg(plan.step(CFG, "anti_s7s99"))["lr"], 2e-5)  # identical to C1
        self.assertFalse(plan.enc_cfg(plan.step(CFG, "plain_noswap"))["swap_aug"])
        st = plan.step(CFG, "eu_llm")
        c = plan.llm_cfg(st, st["candidates"][2])
        self.assertEqual((c["model"], c["epochs"], c["seeds"]), ("Qwen/Qwen2.5-7B-Instruct", 3, [42, 123, 2024]))
        self.assertEqual(plan.llm_cfg(st, st["candidates"][0])["epochs"], 2)
        q = plan.llm_cfg(plan.step(CFG, "qwen14b_en"), plan.step(CFG, "qwen14b_en")["candidates"][0])
        self.assertTrue(q["slim_head"]); self.assertEqual(q["micro_batch"], 4)
        self.assertEqual(q["batch_units"] % q["micro_batch"], 0)

    def test_fallbacks_and_gating(self):
        fam = plan.step(CFG, "fam2_en")["candidates"]
        self.assertFalse(fam[0].get("gated"))           # first candidate needs no token
        self.assertTrue(any(c.get("gated") for c in fam))
        self.assertTrue(plan.step(CFG, "qwen14b_en")["skip_ok"])


class EncoderTraining(unittest.TestCase):
    def test_noswap_trains_on_rows_as_given_and_records_loss(self):
        cfg = dict(ENC_CFG, swap_aug=False)
        model, tok = c1run.train_model(rows(), cfg, "plain", 0.0, 1, "cpu", tok=FakeTok(), encoder=tiny_encoder(), hidden=16)
        self.assertFalse(c1run.LAST_TRAIN["swap_aug"])
        self.assertEqual(c1run.LAST_TRAIN["steps"], 2 * -(-len(rows()) // 8))
        self.assertTrue(c1run.LAST_TRAIN["loss_finite"])
        with self.assertRaises(ValueError):
            c1run.train_model(rows(), cfg, "anti", 0.0, 1, "cpu", tok=FakeTok(), encoder=tiny_encoder(), hidden=16)

    def test_batch1_equals_batched_prediction(self):
        model, tok = c1run.train_model(rows(), ENC_CFG, "plain", 0.0, 1, "cpu", tok=FakeTok(), encoder=tiny_encoder(), hidden=16)
        r = rows()
        a = c1run.predict_proba(model, tok, r, ENC_CFG, "cpu")
        b = [c1run.predict_proba(model, tok, [x], ENC_CFG, "cpu", batch=1)[0] for x in r]
        self.assertLess(float(abs(a - np.array(b)).max()), 1e-5)

    def test_fit_predict_is_train_then_predict(self):
        p1 = c1run.fit_predict(rows(), rows()[:5], ENC_CFG, "plain", 0.0, 3, "cpu", tok=FakeTok(), encoder=tiny_encoder(), hidden=16)
        p2 = c1run.fit_predict(rows(), rows()[:5], ENC_CFG, "plain", 0.0, 3, "cpu", tok=FakeTok(), encoder=tiny_encoder(), hidden=16)
        self.assertEqual(p1.shape, (5, 4))
        self.assertLess(float(abs(p1 - p2).max()), 1e-6)


class Guard(unittest.TestCase):
    def test_collapse_rule(self):
        self.assertTrue(enc.train_collapsed(dict(loss_first=1.2, loss_last=1.15, loss_finite=True)))
        self.assertFalse(enc.train_collapsed(dict(loss_first=1.2, loss_last=0.4, loss_finite=True)))
        self.assertTrue(enc.train_collapsed(dict(loss_first=1.2, loss_last=0.4, loss_finite=False)))
        self.assertFalse(enc.train_collapsed({}))

    def test_fp32_retry_happens_before_prediction(self):
        calls = []

        def train(rows_, cfg, arm, lam, seed, device, max_steps):
            calls.append(("train", cfg.get("autocast", True)))
            c1run.LAST_TRAIN.clear()
            c1run.LAST_TRAIN.update(loss_first=1.2, loss_last=1.19 if cfg.get("autocast", True) else 0.3, loss_finite=True)
            return "m", "t"

        def predict(m, t, test, cfg, device):
            calls.append(("predict", cfg.get("autocast", True)))
            return [[0.25] * 4 for _ in test]

        f = enc.EncFitter("train_loss", train=train, predict=predict, free=lambda m, d: None)
        f(rows(), rows()[:3], {}, "plain", 0.0, 1, "cpu")
        self.assertEqual(calls, [("train", True), ("train", False), ("predict", False)])
        self.assertTrue(f.last_info["fp32_retry"]); self.assertFalse(f.last_info["train_collapsed"])
        calls.clear()
        enc.EncFitter(None, train=train, predict=predict, free=lambda m, d: None)(rows(), rows()[:3], {}, "anti", 0.0, 1, "cpu")
        self.assertEqual(calls, [("train", True), ("predict", True)])  # no guard: never retried

    def test_fp32_master_assert(self):
        with self.assertRaises(ValueError):
            enc.EncFitter._assert_fp32_master({"torch_dtype": "float16"})


class TestPipeline(unittest.TestCase):
    def test_blind_copy(self):
        r = rows()
        blind, back = final.make_blind(r, 5)
        self.assertEqual(len(blind), len(r))
        self.assertEqual(sorted(back.values()), sorted(x["instance_id"] for x in r))
        for b in blind:
            self.assertEqual(set(b), set(final.TEST_FIELDS))
            self.assertTrue(b["instance_id"].startswith("t_"))
            self.assertFalse(any(x["instance_id"] in b["instance_id"] or x["pair_id"] in b["instance_id"] for x in r))
        self.assertNotEqual([back[b["instance_id"]] for b in blind], [x["instance_id"] for x in r])  # shuffled
        self.assertEqual(final.make_blind(r, 5)[0], blind)  # deterministic

    def test_read_test_rows_drops_everything_else(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test.csv"
            with p.open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows()[0]) + ["reverse_pair_id"]); w.writeheader()
                for x in rows():
                    w.writerow(dict(x, reverse_pair_id="z"))
            got = final.read_test_rows(p)
            self.assertEqual(set(got[0]), set(final.TEST_FIELDS))
            sub = final.write_submission(Path(d) / "s" / "sub.csv", [g["instance_id"] for g in got], ["EQUIVALENCE"] * len(got))
            self.assertEqual(sub.read_text().splitlines()[0], "instance_id,label")
            self.assertEqual(len(sub.read_text().splitlines()), len(got) + 1)


class ICL(unittest.TestCase):
    def test_exemplars(self):
        tr = rows(40)
        ex = icl.pick_exemplars(tr, 4, 7)
        self.assertEqual(sorted(e[2] for e in ex), LABELS)
        self.assertEqual(ex, icl.pick_exemplars(tr, 4, 7))
        self.assertNotEqual(ex, icl.pick_exemplars(tr, 4, 8))
        texts = {(r["text1"], r["text2"]) for r in tr}
        self.assertTrue(all((a, b) in texts for a, b, _ in ex))
        self.assertEqual(icl.pick_exemplars(tr, 0, 1), [])

    def test_job_lists(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for split, n in (("train", 30), ("dev", 7)):
                for t in (1, 4):
                    p = root / "final_data" / split / f"dico_nli_{split}_track{t}_participant_labeled.csv"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    with p.open("w", newline="") as fh:
                        w = csv.DictWriter(fh, fieldnames=list(rows()[0])); w.writeheader(); w.writerows(rows(n)[:n])
            zs = icl.job_list(dict(k=0, tracks=[1, 4], chunk=10, seeds=[42], mixed_seeds=[42]), root)
            n_rows = 2 * (len(rows(30)[:30]) + len(rows(7)[:7]))
            self.assertEqual(sum(j[3] - j[2] for j in zs), n_rows)
            fs = icl.job_list(dict(k=4, tracks=[1, 4], seeds=[42, 123], mixed_seeds=[42]), root)
            self.assertEqual(len(fs), 2 * 6 + 6)
            self.assertEqual([j[0] for j in fs[-6:]], [4] * 6)  # Mixed last
            self.assertEqual(fs[0][1], 42)
        self.assertEqual(icl.zs_chunks(25, 10), [(0, 10), (10, 20), (20, 25)])


class LLM(unittest.TestCase):
    def test_fit_check_and_job_count(self):
        st = plan.step(CFG, "qwen14b_en")
        self.assertEqual(llm.n_jobs(st), 6)
        self.assertEqual(llm.n_jobs(plan.step(CFG, "fam2_es")), 18)
        self.assertTrue(llm.fits(0, 12_000, 6, 2, 3000))   # 3 sequential jobs per GPU x 3000 s x 1.3 = 11700
        self.assertFalse(llm.fits(0, 11_000, 6, 2, 3000))
        self.assertTrue(llm.fits(0, None, 6, 2, 1e9))
        self.assertGreater(llm.projected_job_seconds(300, plan.llm_cfg(st)), 1000)

    def test_resolved_skip(self):
        with tempfile.TemporaryDirectory() as d:
            st = plan.step(CFG, "qwen14b_en")
            self.assertIsNone(llm.resolved(st, Path(d)))
            (Path(d) / "resolved.json").write_text(json.dumps(dict(skip=True)))
            self.assertIsNone(llm.resolved(st, Path(d)))
            self.assertEqual(llm.run(st, Path(d), Path(d)), 5)  # c3-r2: nothing to run is a failure, even with skip_ok


if __name__ == "__main__":
    unittest.main()
