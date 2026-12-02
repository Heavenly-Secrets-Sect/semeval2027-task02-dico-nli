"""C2 (PREPARED, NOT RUN): Qwen2.5-7B-Instruct, 4-bit, LoRA r=16 alpha=32 on all linear layers, single-pass prompt classification.

Rule 1: each instance is classified from its own two phrases and languages in one forward pass; no reversal,
pair link, id or row order is used at inference. Training uses swap augmentation (each ordered pair also
appears reversed, training-only). Needs peft + bitsandbytes (pip install inside the Kaggle stage).

    python -m dico_nli.c2_llm_lora --out results/c2          # same CV/OOF/resume layout as c1; GPU required

The class is read from the logits of four answer letters at the last prompt position (restricted-vocab CE).
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np

from .data import LABELS, REVERSE
from .c1 import run as c1run
from .c1.units import flip, training_units

CLASSES = sorted(LABELS)
LETTERS = ["A", "B", "C", "D"]  # letter k <-> CLASSES[k]
LANG = {"en": "English", "es": "Spanish", "eu": "Basque"}
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "c2_llm_lora_qwen25_7b.json"

SYSTEM = ("You judge the directional semantic relation between two short phrases. "
          "A: phrase 1 entails phrase 2 is false but phrase 2 entails phrase 1 (BACKWARD_ENTAILMENT). "
          "B: both entail each other (EQUIVALENCE). "
          "C: phrase 1 entails phrase 2 but not the reverse (FORWARD_ENTAILMENT). "
          "D: none of these (NEGATIVE_OTHER). Answer with one letter.")


def build_prompt(t1: str, t2: str, l1: str = "", l2: str = "") -> str:
    """Prompt from the instance's own two phrases and their languages only."""
    n1, n2 = LANG.get(l1, l1 or "unknown"), LANG.get(l2, l2 or "unknown")
    return (f"Phrase 1 ({n1}): {t1}\nPhrase 2 ({n2}): {t2}\n"
            "Relation (A=BACKWARD_ENTAILMENT, B=EQUIVALENCE, C=FORWARD_ENTAILMENT, D=NEGATIVE_OTHER):")


def load_llm(cfg: dict, device: str):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(cfg["model"], quantization_config=bnb, torch_dtype=torch.float16, device_map={"": 0})
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    lcfg = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                      target_modules=cfg["lora_target"], task_type="CAUSAL_LM")
    return tok, get_peft_model(base, lcfg)


def fit_predict(train_rows, test_rows, cfg, arm, lam, seed, device, max_steps=None) -> np.ndarray:
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    tok, model = load_llm(cfg, device)
    letter_ids = [tok.encode(" " + c, add_special_tokens=False)[-1] for c in LETTERS]
    sys_prefix = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": "{}"}],
                                         tokenize=False, add_generation_prompt=True)

    def logits(batch):  # batch: list of (t1, t2, l1, l2)
        texts = [sys_prefix.replace("{}", build_prompt(*b)) for b in batch]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=cfg["max_len"]).to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            return model(**enc).logits[:, -1, letter_ids].float()

    units = training_units(train_rows)
    lang = {(r["text1"], r["text2"]): (r.get("text1_lang", ""), r.get("text2_lang", "")) for r in train_rows}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    bs, acc = cfg["batch_units"], cfg["grad_accum"]
    total = max_steps or cfg["epochs"] * math.ceil(len(units) / (bs * acc))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(cfg["warmup"] * total))) * max(0.0, 1 - s / total))
    scaler = torch.amp.GradScaler("cuda")
    rng, step, micro = random.Random(seed), 0, 0
    model.train()
    while step < total:
        order = list(range(len(units))); rng.shuffle(order)
        for i in range(0, len(order), bs):
            if step >= total:
                break
            batch = [units[j] if rng.random() < 0.5 else flip(units[j]) for j in order[i:i + bs]]  # swap augmentation, training-only
            x = [(a, b, *lang.get((a, b), lang.get((b, a), ("", ""))[::-1])) for a, b, _ in batch]
            y = torch.tensor([CLASSES.index(lab) for _, _, lab in batch], device="cuda")
            loss = torch.nn.functional.cross_entropy(logits(x), y) / acc
            scaler.scale(loss).backward(); micro += 1
            if micro % acc == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(test_rows), 16):  # each instance independently (own prompt, own forward pass)
            b = test_rows[i:i + 16]
            out.append(torch.softmax(logits([(r["text1"], r["text2"], r.get("text1_lang", ""), r.get("text2_lang", "")) for r in b]), -1).cpu().numpy())
    del model, opt
    torch.cuda.empty_cache()
    return np.concatenate(out)


def main(argv=None) -> int:
    cfg = c1run.load_config(argv, DEFAULT_CONFIG)
    ap = c1run.build_parser(cfg, DEFAULT_CONFIG)
    ap.set_defaults(out=Path("results/c2"), arm="plain")
    a = ap.parse_args(argv)
    a.arm_label = "llm_lora"
    if a.model:
        cfg["model"] = a.model
    if a.mode == "aggregate":
        c1run.aggregate(a.out, cfg, "C2", a.root); return 0
    return c1run.run_jobs(a, cfg, fitter=fit_predict)


if __name__ == "__main__":
    sys.exit(main())
