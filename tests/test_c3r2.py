"""C3 round 2 tests (CPU, seconds, no downloads): config, the c3-r1 smoke-gate path bug, no silent skips, smoke on the longest
rows, answer prefill + mass check, fp32 submission path, FAILED_TRAINING, pinned environment, run_kaggle.sh self-smoke."""
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from dico_nli.c2_llm_lora import prompt
from dico_nli.c3 import enc, final, icl, llm, plan
from dico_nli.c3 import run as c3run

REPO = Path(__file__).resolve().parents[1]
CFG2 = plan.load(REPO / "configs" / "c3r2_round.json")


class Config(unittest.TestCase):
    def test_valid_sessions_cover_steps_once_and_are_short(self):
        self.assertEqual(plan.validate(CFG2), [])
        steps = [s for k in CFG2["sessions"] for s in CFG2["sessions"][k]["steps"]]
        self.assertEqual(sorted(steps), sorted(CFG2["steps"]))
        self.assertEqual(len(steps), len(set(steps)))
        self.assertGreaterEqual(len(CFG2["sessions"]), 8)
        for k, s in CFG2["sessions"].items():
            self.assertLessEqual(s["est_gpu_h"] / 2 + 0.6, 10.0, f"session {k} too long")  # HARD_STOP = 10.25 h at budget 11.5

    def test_preregistered_arms_join_their_earlier_seeds(self):
        for t, name in ((1, "qwen7b_en_s7s99"), (2, "qwen7b_es_s7s99"), (3, "qwen7b_eu_s7s99")):
            st = plan.step(CFG2, name)
            self.assertEqual((st["seeds"], st["tracks"], st["prefix"]), ([7, 99], [t], "c2"))
            self.assertEqual([c["arm_id"] for c in st["candidates"]], ["llm_lora"])  # = the C2 arm
            cfg = plan.llm_cfg(st, st["candidates"][0])
            base = json.loads(plan.LLM_BASE.read_text())
            for k in ("lr", "epochs", "lora_r", "micro_batch", "batch_units", "max_phrase_tokens", "holdout_frac"):
                self.assertEqual(cfg[k], base[k])  # identical protocol to C2
            self.assertFalse(cfg.get("answer_prefill"))
        st = plan.step(CFG2, "noswap_s7s99")
        self.assertEqual((st["arm_id"], st["seeds"], st["overrides"]), ("plain_noswap", [7, 99], {"swap_aug": False}))

    def test_one_family_per_llm_step_no_silent_fallback_and_gated_flags(self):
        for name in CFG2["steps"]:
            st = plan.step(CFG2, name)
            self.assertFalse(st.get("skip_ok"), name)
            if st["kind"] == "llm":
                self.assertEqual(len(st["candidates"]), 1, name)
                c = st["candidates"][0]
                self.assertIn("/", c["model"])  # full org/name ids only
                self.assertEqual(bool(c.get("gated")), c["model"].startswith(("meta-llama/", "CohereLabs/")))

    def test_icl_rows_have_prefill_and_new_arm_ids(self):
        for name, arm in (("icl_zs_pf", "qwen7b_zs_pf"), ("icl_fs4_pf", "qwen7b_fs4_pf")):
            st = plan.step(CFG2, name)
            self.assertEqual(st["arm_id"], arm)
            self.assertTrue(plan.llm_cfg(st)["answer_prefill"])

    def test_config_env_var_selects_the_round(self):
        out = subprocess.run(["python3", "-c", "from dico_nli.c3 import plan; print(plan.CONFIG.name)"], capture_output=True, text=True,
                             env={"PYTHONPATH": str(REPO / "src"), "C3_CONFIG": "configs/c3r2_round.json", "PATH": "/usr/bin:/bin"})
        self.assertEqual(out.stdout.strip(), "c3r2_round.json", out.stderr)


class SmokeGatePath(unittest.TestCase):
    """c3-r1 bug: llm.py passed <C3>/<step> as --out and run.py appended the step again. Exercise the REAL argument plumbing."""

    def _fake_child(self, write_job: bool):
        def fake_run(cmd, env=None, stdin=None):
            args = cmd[cmd.index("dico_nli.c3.run") + 1:]

            def fake_candidate(st, idx, root, out):
                d = out / f"smoke_{st['candidates'][idx]['arm_id']}"
                if write_job:
                    (d / "jobs" / "x").mkdir(parents=True)
                    (d / "jobs" / "x" / "t1_s42_f0.json").write_text(json.dumps(dict(scores=dict(weighted_f1=.5, hard_cons=.5, soft_cons=.5), train_tok_per_s=300)))
                    (d / "oof" / "x" / "track1").mkdir(parents=True)
                    (d / "oof" / "x" / "track1" / "s42_f0.csv").write_text(
                        "instance_id,label,p_BACKWARD_ENTAILMENT,p_EQUIVALENCE,p_FORWARD_ENTAILMENT,p_NEGATIVE_OTHER\ni1,EQUIVALENCE,.1,.7,.1,.1\n")
                return 0
            with mock.patch.object(llm, "smoke_candidate", fake_candidate):
                rc = c3run.main(args + ["--config", str(REPO / "configs" / "c3r2_round.json")])
            return SimpleNamespace(returncode=rc)
        return fake_run

    def test_parent_finds_the_child_smoke_job(self):
        with tempfile.TemporaryDirectory() as d:
            st = plan.step(CFG2, "mistral7b_en")
            out = Path(d) / "c3" / st["name"]  # what run.py passes to llm.smoke
            with mock.patch.object(llm.subprocess, "run", self._fake_child(True)):
                self.assertEqual(llm.smoke(st, Path(d), out), 0)
            info = json.loads((out / "resolved.json").read_text())
            self.assertEqual((info["arm_id"], info["skip"]), ("mistral7b_lora", False))
            self.assertFalse((out / st["name"]).exists())  # no doubled step directory

    def test_no_candidate_passing_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as d:
            st = dict(plan.step(CFG2, "mistral7b_en"), skip_ok=True)
            out = Path(d) / "c3" / st["name"]
            with mock.patch.object(llm.subprocess, "run", self._fake_child(False)):
                self.assertEqual(llm.smoke(st, Path(d), out), 5)
            self.assertEqual(llm.smoke(st, Path(d), out), 5)  # resolved.json says skip -> still 5
            self.assertEqual(llm.run(st, Path(d), out), 5)

    def test_gated_without_token_fails(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("HF_TOKEN", None)
            st = plan.step(CFG2, "llama8b_en")
            self.assertEqual(llm.smoke(st, Path(d), Path(d) / "s"), 5)


class SmokeRows(unittest.TestCase):
    def test_longest_rows_wrapper(self):
        seen = {}

        class F:
            last_info = {"a": 1}

            def __call__(self, train, test, *a, **kw):
                seen["train"] = train
                return "p"
        rows = [dict(text1="x" * i, text2="y", pair_id=str(i)) for i in range(100)]
        w = llm.longest_rows(F(), n=5)
        self.assertEqual(w(rows, [], {}, "plain", 0.0, 1, "cuda", max_steps=2), "p")
        self.assertEqual([len(r["text1"]) for r in seen["train"]], [99, 98, 97, 96, 95])
        self.assertEqual(w.last_info, {"a": 1})


class Prefill(unittest.TestCase):
    def test_prompt_prefill(self):
        ex = [("a", "b", "EQUIVALENCE")]
        m = prompt.chat_messages(ex, prefill=prompt.PREFILL)
        self.assertEqual(m[2], {"role": "assistant", "content": "Answer: B"})
        self.assertEqual(prompt.chat_messages(ex)[2]["content"], "B")  # QLoRA arms unchanged (C2 protocol)
        self.assertTrue(prompt.plain_prompt().endswith("Answer:"))

    def test_mass_gate(self):
        self.assertFalse(icl.mass_ok(None))
        self.assertFalse(icl.mass_ok(0.49))
        self.assertTrue(icl.mass_ok(0.5))

    def test_variant_ids_and_engine_wiring(self):
        from dico_nli.c2_llm_lora.engine import LoraEngine

        class Tok:
            def encode(self, s, add_special_tokens=False):
                return {"A": [10], "B": [11], "C": [12], "D": [13], " A": [20], " B": [21], " C": [22], " D": [23]}[s]
        e = LoraEngine.__new__(LoraEngine)
        e.tok = Tok()
        self.assertEqual(e._variant_ids(), [[10, 20], [11, 21], [12, 22], [13, 23]])
        src = (REPO / "src" / "dico_nli" / "c2_llm_lora" / "engine.py").read_text()
        self.assertIn("add_generation_prompt=True) + self.prefill", src)


class Fp32AndTraining(unittest.TestCase):
    def test_submission_prediction_is_fp32(self):
        self.assertFalse(final.fp32({"autocast": True, "lr": 1})["autocast"])
        src = (REPO / "src" / "dico_nli" / "c3" / "final.py").read_text()
        self.assertEqual(len(re.findall(r"predict_proba\(model, tok, [^\n]*\bcfg\b, device", src)), 0)  # never the fp16 cfg

    def test_enc_failed_training_is_not_a_result(self):
        import dico_nli.c1.run as c1run
        calls = []

        def train(rows, cfg, arm, lam, seed, device, max_steps):
            c1run.LAST_TRAIN.clear(); c1run.LAST_TRAIN.update(loss_first=1.2, loss_last=1.19, loss_finite=True)
            return "m", "t"
        f = enc.EncFitter("train_loss", train=train, predict=lambda *a: calls.append("pred"), free=lambda *a: None, fail_collapsed=True)
        with self.assertRaises(RuntimeError):
            f([], [], {}, "plain", 0.0, 1, "cpu")
        self.assertEqual(calls, [])


class Environment(unittest.TestCase):
    def test_pinned_requirements_and_no_upgrade_installs(self):
        lines = [l.strip() for l in (REPO / "requirements-c3.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
        self.assertTrue(lines)
        for l in lines:
            self.assertRegex(l, r"^[A-Za-z0-9_.\-]+==[0-9][0-9A-Za-z.]*$")
        sh = (REPO / "run_kaggle.sh").read_text()
        self.assertNotRegex(sh, r"pip install[^\n]*(-U|--upgrade)")
        self.assertIn("pip freeze", sh)

    def test_self_smoke_fails_fast_in_run_kaggle(self):
        sh = (REPO / "run_kaggle.sh").read_text()
        block = sh[sh.index("  c3_round)"):sh.index("unknown STAGE")]
        self.assertIn("SELF-SMOKE FAIL $step\" >&2; exit 5", block)
        self.assertIn("SKIPPED", block)
        self.assertIn("produced NO result", block)
        self.assertIn("-s tests -p 'test_rule1.py'", block)  # by file path since 7c2ec08 (Kaggle's own 'tests' package shadowed ours)
        yml = (REPO / "kaggle-run.yml").read_text()
        if "STAGE=c3_round" not in yml:  # the manifest moved on to the final-fit round (tests/test_ff.py checks it)
            return
        self.assertRegex(yml, r"C3_CONFIG=configs/c3r[24]_round\.json")  # c3-r2/r3, then c3-r4 (same harness)
        self.assertIn("BUDGET_HOURS=11.5", yml)
        self.assertRegex(yml, r"(?m)^budget_hours: 11\.5\b")
        n = int(re.search(r"^sessions:\s*(\d+)", yml, re.M).group(1))
        cfg = plan.load(REPO / re.search(r"C3_CONFIG=(configs/c3r[24]_round\.json)", yml).group(1))
        self.assertEqual(n, len(cfg["sessions"]))  # the manifest runs every session of the round it points to


if __name__ == "__main__":
    unittest.main()


class SmokeDoesNotTripTheLossGuard(unittest.TestCase):
    """c3-r2 checker: the noswap smoke (2 steps) went 1.4437 -> 1.4587 in c3-r1; the train-loss guard must not fire on a smoke."""

    def _fitter(self, losses):
        def train(rows, cfg, arm, lam, seed, device, max_steps):
            enc.c1run.LAST_TRAIN.clear()
            enc.c1run.LAST_TRAIN.update(losses)
            return object(), object()
        return enc.EncFitter(guard="train_loss", fail_collapsed=True, train=train,
                             predict=lambda *a, **k: [[0.25] * 4], free=lambda *a, **k: None)

    def test_smoke_with_flat_loss_passes(self):
        f = self._fitter({"loss_first": 1.4437, "loss_last": 1.4587, "loss_finite": True})
        out = f([], [], {}, "plain", 0.0, 42, "cpu", max_steps=2)
        self.assertEqual(out, [[0.25] * 4])
        self.assertIsNone(f.last_info["train_collapsed"])

    def test_real_fit_with_flat_loss_still_fails(self):
        f = self._fitter({"loss_first": 1.4437, "loss_last": 1.4587, "loss_finite": True})
        with self.assertRaises(RuntimeError):
            f([], [], {}, "plain", 0.0, 42, "cpu", max_steps=None)
