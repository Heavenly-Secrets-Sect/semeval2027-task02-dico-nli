"""Codabench rule 1 guard: the submission path must never use pair links, joint decode or the layout rule."""
import ast
import subprocess
import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
SUBMISSION_PKGS = ["c1", "c1b", "c2_llm_lora", "c3", "ff"]
SUBMISSION_FILES = [SRC / "dico_nli" / "data.py", SRC / "dico_nli" / "evalutil.py", SRC / "dico_nli" / "models.py", SRC / "dico_nli" / "harness.py"]


def submission_files():
    out = list(SUBMISSION_FILES)
    for p in SUBMISSION_PKGS:
        path = SRC / "dico_nli" / p
        out += sorted(path.rglob("*.py")) if path.is_dir() else [path]
    return [p for p in out if p.exists()]


def imported_names(path: Path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name
        elif isinstance(node, ast.ImportFrom):
            yield ("." * node.level) + (node.module or "")
            for a in node.names:
                yield ("." * node.level) + (node.module or "") + "." + a.name


class Rule1(unittest.TestCase):
    def test_static_no_analysis_imports(self):
        files = submission_files()
        self.assertTrue(any("c1" in str(f) for f in files))
        for f in files:
            for name in imported_names(f):
                self.assertNotIn("analysis", name.replace("..", ".").split("."), f"{f} imports {name}")
                self.assertFalse(name.endswith(("link_reverses", "decode.decode")), f"{f} imports {name}")

    def test_static_no_link_reverses_symbol(self):
        for f in submission_files():
            text = f.read_text()
            self.assertNotIn("link_reverses", text, f)
            self.assertNotIn("struct=True", text, f)

    def test_dynamic_import_pulls_no_analysis_module(self):
        code = ("import sys; import dico_nli.data, dico_nli.evalutil, dico_nli.models, dico_nli.c1.units, dico_nli.c1.model, dico_nli.c1.run, dico_nli.c1b.run, dico_nli.c1b.models, dico_nli.c1b.check_smoke, dico_nli.c2_llm_lora.run, dico_nli.c2_llm_lora.guard, dico_nli.c2_llm_lora.prompt, dico_nli.c2_llm_lora.plan, dico_nli.c2_llm_lora.engine, dico_nli.harness, dico_nli.c3.plan, dico_nli.c3.run, dico_nli.c3.enc, dico_nli.c3.final, dico_nli.c3.icl, dico_nli.c3.llm, dico_nli.ff.plan, dico_nli.ff.ensemble, dico_nli.ff.package, dico_nli.ff.testdata, dico_nli.ff.hub, dico_nli.ff.fit, dico_nli.ff.testtime, dico_nli.ff.run;"
                "bad=[m for m in sys.modules if m.startswith('dico_nli.analysis')]; assert not bad, bad")
        r = subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_c1b_refuses_anti_arm(self):
        from dico_nli.c1b import run as r
        self.assertEqual(r.main(["--model-key", "mdeberta", "--arm", "anti", "--mode", "aggregate"]), 2)
        for f in (SRC / "dico_nli" / "c1b").glob("*.py"):
            self.assertNotIn("AntiClassifier", f.read_text(), f)

    def test_predict_path_reads_only_the_two_phrases(self):
        """predict_proba (shared by C1/C1b/C3, used by fit_predict) must never touch ids or pair links: only text1/text2 keys."""
        tree = ast.parse((SRC / "dico_nli" / "c1" / "run.py").read_text())
        fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        keys = {n.value for n in ast.walk(fns["predict_proba"]) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        self.assertTrue({"text1", "text2"} <= keys)
        for bad in ("pair_id", "instance_id", "reverse_pair_id", "id", "label"):
            self.assertNotIn(bad, keys)
        fp = {n.id for n in ast.walk(fns["fit_predict"]) if isinstance(n, ast.Name)}
        self.assertIn("predict_proba", fp)  # fit_predict predicts through predict_proba only
        fpk = {n.value for n in ast.walk(fns["fit_predict"]) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        self.assertFalse({"pair_id", "instance_id", "reverse_pair_id"} & fpk)

    def test_c3_test_pipeline_never_reads_pair_links(self):
        """c3.final: the test reader keeps only TEST_FIELDS; predict_test passes only text1/text2; the anti head is never used."""
        from dico_nli.c3 import final
        self.assertEqual(set(final.TEST_FIELDS) & set(final.FORBIDDEN_FIELDS), set())
        src = (SRC / "dico_nli" / "c3" / "final.py").read_text()
        self.assertNotIn("AntiClassifier", src)
        self.assertNotIn('"anti"', src)
        tree = ast.parse(src)
        fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        keys = {n.value for n in ast.walk(fns["predict_test"]) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        self.assertEqual(keys & {"pair_id", "reverse_pair_id", "label", "instance_id"}, set())
        self.assertTrue({"text1", "text2"} <= keys)
        seen = []
        out = final.predict_test(lambda a, b: seen.append((a, b)) or [0.25] * 4, [dict(instance_id="x", text1="a", text2="b", pair_id="P", label="L")])
        self.assertEqual(seen, [("a", "b")])
        self.assertEqual(out, [[0.25] * 4])

    def test_c3_icl_exemplars_come_from_training_rows_only(self):
        """pick_exemplars sees only the training rows it is given; icl.run selects them from `train`, never from `test`."""
        src = (SRC / "dico_nli" / "c3" / "icl.py").read_text()
        self.assertIn('pick_exemplars(train, st["k"]', src)
        self.assertNotIn("pick_exemplars(test", src)
        fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "pick_exemplars")
        self.assertEqual([a.arg for a in fn.args.args], ["train_rows", "k", "seed"])

    def test_c3_retry_signals_are_training_only(self):
        """enc.EncFitter decides the fp32 retry from the TRAINING loss before predicting the evaluated rows (one predict call, last)."""
        src = (SRC / "dico_nli" / "c3" / "enc.py").read_text()
        call = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "__call__")
        pred = [n.lineno for n in ast.walk(call) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "predict"]
        guard = [n.lineno for n in ast.walk(call) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "train_collapsed"]
        self.assertEqual(len(pred), 1)
        self.assertTrue(guard and all(g < pred[0] for g in guard))
        self.assertFalse(any("c1b" in n for n in imported_names(SRC / "dico_nli" / "c3" / "enc.py")))  # no RobustFitter

    def test_c2_files_are_covered(self):
        names = {f.name for f in submission_files() if f.parent.name == "c2_llm_lora"}
        self.assertTrue({"run.py", "engine.py", "guard.py", "prompt.py", "plan.py"} <= names, names)

    def test_c2_predict_path_reads_only_the_two_phrases(self):
        """LoraEngine.proba/_logits/_encode and build_user: no id-like key, no pair_id; only text1/text2 (+ labels never read at predict time)."""
        base = SRC / "dico_nli" / "c2_llm_lora"
        tree = ast.parse((base / "engine.py").read_text())
        fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        keys = set()
        for name in ("proba", "_logits", "_encode"):
            keys |= {n.value for n in ast.walk(fns[name]) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        self.assertIn("text1", keys)
        self.assertIn("text2", keys)
        for bad in ("pair_id", "instance_id", "reverse_pair_id", "id", "label"):
            self.assertNotIn(bad, keys)
        attrs = {n.attr for name in ("proba", "_logits", "_encode") for n in ast.walk(fns[name]) if isinstance(n, ast.Attribute)}
        self.assertFalse({"pair_id", "instance_id"} & attrs)
        ptree = ast.parse((base / "prompt.py").read_text())
        bu = next(n for n in ast.walk(ptree) if isinstance(n, ast.FunctionDef) and n.name == "build_user")
        self.assertEqual([a.arg for a in bu.args.args], ["t1", "t2", "l1", "l2", "with_lang"])

    def test_c2_retry_decision_uses_heldout_training_split_only(self):
        """guard.Guarded must call verdict() on val_rows (training holdout) and must not feed test predictions into it."""
        src = (SRC / "dico_nli" / "c2_llm_lora" / "guard.py").read_text()
        self.assertIn("verdict(self.engine.proba(val_rows)", src)
        call = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "__call__")
        lines = [n.lineno for n in ast.walk(call) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "proba"]
        test_line = max(lines)  # the last proba() call is on `test`, after the retry loop
        self.assertTrue(all(n.lineno < test_line for n in ast.walk(call) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "verdict"))

    def test_c2_refuses_anti_arm(self):
        from dico_nli.c2_llm_lora import run as r
        self.assertEqual(r.main(["--arm", "anti", "--mode", "aggregate"]), 2)

    def test_c1b_analysis_not_imported_by_submission_code(self):
        for f in submission_files():
            self.assertNotIn("paired_dev", f.read_text(), f)

    def test_analysis_is_labelled(self):
        for f in (SRC / "dico_nli" / "analysis").glob("*.py"):
            self.assertIn("DEV ANALYSIS ONLY", f.read_text(), f)


if __name__ == "__main__":
    unittest.main()
