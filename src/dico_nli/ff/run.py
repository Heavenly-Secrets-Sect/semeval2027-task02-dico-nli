"""FF driver (run_kaggle.sh stages ff_fit and ff_test call these; one subcommand per step).

    python -m dico_nli.ff.run fit --session 1 --smoke --root R --work W --store S      # self-smoke (GPU 0)
    python -m dico_nli.ff.run fit --session 1 --root R --work W --store S --shard 0/2   # one GPU worker
    python -m dico_nli.ff.run fit-summary --session 1 --work W
    python -m dico_nli.ff.run test-prepare --session 1 --root R --work W --store S --source hf|repo|dir|rehearsal
    python -m dico_nli.ff.run test-llm --component qwen7b_lora --root R --work W [--smoke]
    python -m dico_nli.ff.run test-enc --session 1 --root R --work W [--smoke] [--shard 0/2]
    python -m dico_nli.ff.run test-validator-smoke --root R --work W
    python -m dico_nli.ff.run test-final --root R --work W
    python -m dico_nli.ff.run list-llm --session 1            # LLM components of the test session (for the shell)
Nothing here imports dico_nli.analysis (rule 1; tests/test_rule1.py).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .. import data
from . import plan


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=plan.CONFIG)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, *extra):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, default=data.DEFAULT_ROOT)
        p.add_argument("--work", type=Path, default=Path("results/ff"))
        p.add_argument("--store", type=Path, default=Path("results/ff_store"))
        p.add_argument("--session", type=int, default=1)
        p.add_argument("--shard", default="0/1")
        p.add_argument("--smoke", action="store_true")
        for e in extra:
            p.add_argument(*e[0], **e[1])
        return p
    add("fit"); add("fit-summary"); add("test-enc"); add("test-validator-smoke"); add("test-final"); add("list-llm")
    add("test-prepare", (["--source"], dict(default=os.environ.get("FF_TEST_SOURCE", "hf"))))
    add("test-llm", (["--component"], dict(required=True)))
    a = ap.parse_args(argv)
    cfg = plan.load(a.config)
    errs = plan.validate(cfg)
    if errs:
        print("FF CONFIG INVALID:", errs, file=sys.stderr)
        return 3
    if a.cmd == "list-llm":
        from .testtime import parts
        sess = plan.test_session(cfg, a.session)
        print(" ".join(n for n in sess["components"] if cfg["components"][n]["kind"] == "llm") if "llm" in parts() else "")
        return 0
    if a.cmd == "fit":
        from . import fit
        return fit.run(cfg, a.session, a.root, a.work, a.store, a.shard, a.smoke)
    if a.cmd == "fit-summary":
        from . import fit
        return fit.summary(cfg, a.session, a.work)
    from . import testtime
    if a.cmd == "test-prepare":
        return testtime.prepare(cfg, a.session, a.root, a.work, a.store, a.source)
    if a.cmd == "test-llm":
        return testtime.llm(cfg, a.component, a.work, a.root, a.smoke)
    if a.cmd == "test-enc":
        return testtime.enc(cfg, a.session, a.work, a.root, a.shard, a.smoke)
    if a.cmd == "test-validator-smoke":
        return testtime.validator_smoke(a.root, a.work)
    if a.cmd == "test-final":
        return testtime.finalize(cfg, a.root, a.work)
    return 2


if __name__ == "__main__":
    sys.exit(main())
