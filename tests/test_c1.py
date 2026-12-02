import json
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import BertConfig, BertModel

from dico_nli.c1 import run
from dico_nli.c1.model import CLASSES, IDX, AntiClassifier, PlainClassifier, consistency_kl, permute_reverse, unit_loss
from dico_nli.c1.units import flip, training_units


def tiny():
    torch.manual_seed(0)
    return BertModel(BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32))


def views(n=4, L=6):
    g = torch.Generator().manual_seed(1)
    ab = torch.randint(1, 50, (n, L), generator=g)
    ba = torch.randint(1, 50, (n, L), generator=g)
    mk = lambda ids: {"input_ids": ids, "attention_mask": torch.ones_like(ids), "token_type_ids": torch.zeros_like(ids)}
    return mk(ab), mk(ba)


class Model(unittest.TestCase):
    def test_anti_is_equivariant_by_construction(self):
        m = AntiClassifier(tiny(), 16).eval()
        ab, ba = views()
        with torch.no_grad():
            z_ab, z_ba = m.logits(ab, ba), m.logits(ba, ab)
        self.assertTrue(torch.allclose(z_ba, permute_reverse(z_ab), atol=1e-5))
        self.assertTrue(torch.allclose(z_ab[:, IDX["FORWARD_ENTAILMENT"]], -z_ab[:, IDX["BACKWARD_ENTAILMENT"]]))
        self.assertLess(consistency_kl(z_ab, z_ba).item(), 1e-6)

    def test_plain_single_pass_ignores_reverse_view(self):
        m = PlainClassifier(tiny(), 16).eval()
        ab, ba = views()
        with torch.no_grad():
            self.assertTrue(torch.equal(m.logits(ab, None), m.logits(ab, ba)))
        self.assertFalse(m.reverses_internally)
        self.assertTrue(AntiClassifier(tiny(), 16).reverses_internally)

    def test_kl_zero_iff_reversal_consistent_and_positive_otherwise(self):
        z = torch.randn(5, 4)
        self.assertAlmostEqual(consistency_kl(z, permute_reverse(z)).item(), 0.0, places=6)
        self.assertGreater(consistency_kl(z, z + torch.randn(5, 4)).item(), 0.0)

    def test_kl_direction_matches_definition(self):
        a, b = torch.randn(3, 4), torch.randn(3, 4)
        p = torch.softmax(a, -1); q = permute_reverse(torch.softmax(b, -1))
        want = (p * (p.log() - q.log())).sum(-1).mean()
        self.assertAlmostEqual(consistency_kl(a, b).item(), want.item(), places=5)

    def test_unit_loss_backward_both_arms(self):
        for cls in (PlainClassifier, AntiClassifier):
            m = cls(tiny(), 16)
            ab, ba = views(3)
            both = {k: torch.cat([ab[k], ba[k]]) for k in ab}
            loss, info = unit_loss(m, both, 3, torch.tensor([0, 1, 3]), 0.5)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))

    def test_lambda_zero_has_no_kl_term(self):
        m = PlainClassifier(tiny(), 16).eval()
        ab, ba = views(3)
        both = {k: torch.cat([ab[k], ba[k]]) for k in ab}
        y = torch.tensor([0, 1, 3])
        l0, i = unit_loss(m, both, 3, y, 0.0)
        l1, _ = unit_loss(m, both, 3, y, 1.0)
        self.assertAlmostEqual(l0.item(), i["ce"], places=5)
        self.assertAlmostEqual(l1.item() - l0.item(), i["kl"], places=4)


class Units(unittest.TestCase):
    rows = [dict(pair_id="p", text1="a", text2="b", text1_lang="en", text2_lang="en", label="FORWARD_ENTAILMENT"),
            dict(pair_id="p", text1="b", text2="a", text1_lang="en", text2_lang="en", label="BACKWARD_ENTAILMENT"),
            dict(pair_id="q", text1="x", text2="y", text1_lang="en", text2_lang="en", label="NEGATIVE_OTHER")]

    def test_pair_is_one_unit(self):
        self.assertEqual(training_units(self.rows), [("a", "b", "FORWARD_ENTAILMENT"), ("x", "y", "NEGATIVE_OTHER")])

    def test_flip(self):
        self.assertEqual(flip(("a", "b", "FORWARD_ENTAILMENT")), ("b", "a", "BACKWARD_ENTAILMENT"))


class Driver(unittest.TestCase):
    def test_jobs_and_shards(self):
        jobs = run.list_jobs(["plain_l0", "anti"], [1, 4], [42, 123], [42], 5, True)
        self.assertEqual(len(jobs), (2 + 1) * 2 * 6)
        self.assertEqual(len(jobs[0::2]) + len(jobs[1::2]), len(jobs))
        self.assertEqual(len(set(map(str, jobs))), len(jobs))

    def test_arm_name(self):
        self.assertEqual(run.arm_name("plain", 0.0), "plain_l0")
        self.assertEqual(run.arm_name("plain", 0.5), "plain_l0.5")
        self.assertEqual(run.arm_name("anti", None), "anti")

    def _write(self, out, arm, track, seed, fold, w, h):
        p = out / "jobs" / arm / f"t{track}_s{seed}_f{fold}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(dict(arm=arm, track=track, seed=seed, fold=fold, seconds=10.0, scores=dict(weighted_f1=w, hard_cons=h, soft_cons=0.9))))

    def test_select_lambda_and_kill_rule(self):
        cfg = json.loads(run.DEFAULT_CONFIG.read_text())
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            for f in range(2):
                self._write(out, "plain_l0", 1, 42, f, .70, .70)
                self._write(out, "plain_l0.5", 1, 42, f, .72, .74)
                self._write(out, "plain_l1", 1, 42, f, .71, .73)
                self._write(out, "anti", 1, 42, f, .71, .71)
            self.assertEqual(run.select_lambda(out, 1), 0.5)
            s = run.aggregate(out, cfg)
            self.assertTrue(s["_kill_rule_A"]["kill_A"])  # +0.01 < 0.02
            self.assertAlmostEqual(s["_kill_rule_A"]["mean_gain_EN_ES_EU"], 0.01, places=4)
            self.assertTrue((out / "runs_rows.csv").exists())
            self._write(out, "anti", 1, 42, 0, .8, .8); self._write(out, "anti", 1, 42, 1, .8, .8)
            self.assertFalse(run.aggregate(out, cfg)["_kill_rule_A"]["kill_A"])


if __name__ == "__main__":
    unittest.main()


class C2Prompt(unittest.TestCase):
    def test_prompt_uses_only_instance_text(self):
        from dico_nli.c2_llm_lora import build_prompt, CLASSES, LETTERS
        p = build_prompt("Everyone is hungry", "Someone is hungry", "en", "es")
        self.assertIn("Phrase 1 (English): Everyone is hungry", p)
        self.assertIn("Phrase 2 (Spanish): Someone is hungry", p)
        self.assertEqual(len(CLASSES), len(LETTERS))
        self.assertEqual(CLASSES[0], "BACKWARD_ENTAILMENT")  # letter A
