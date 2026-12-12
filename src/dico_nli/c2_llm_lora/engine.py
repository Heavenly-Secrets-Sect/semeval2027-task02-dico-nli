"""LoRA engine (needs torch, peft, transformers, bitsandbytes for nf4). One frozen base per process, a fresh adapter per job.

Prediction (`proba`) reads only row["text1"], row["text2"] (+ languages if cfg["prompt_lang"]); one prompt per instance,
no pair link, id or row order. Training (`train`) builds units from the pair links (swap augmentation), training only.
The class is read from the logits of the four answer letters at the last prompt position: the hidden state is multiplied
by the four lm_head rows directly, so the 152k-vocabulary logits are never materialised.
"""
from __future__ import annotations

import gc
import math
import random
import time
from pathlib import Path

import numpy as np

from ..c1.units import flip, training_units
from .prompt import CLASSES, LETTERS, PREFILL, SYSTEM, build_user, chat_messages, clip_phrase, plain_prompt


class LoraEngine:
    def __init__(self, cfg: dict):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.cfg = torch, cfg
        name, quant = cfg["model"], cfg.get("quant", "nf4")
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = dict(torch_dtype=torch.float16, device_map={"": 0})
        # quant: nf4 = quantise on load; prequant = checkpoint already stored in bnb 4-bit (our config overrides its loading
        # attributes, so compute stays fp16, never bf16 on a T4); fp16 = no bitsandbytes
        if quant in ("nf4", "prequant"):
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                                                           bnb_4bit_use_double_quant=True)
        self.base = AutoModelForCausalLM.from_pretrained(name, **kw)
        self.base.config.use_cache = False
        self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.base.enable_input_require_grads()
        for p in self.base.parameters():
            p.requires_grad_(False)
        assert self.base.lm_head.weight.dtype in (torch.float16, torch.float32), "lm_head is quantised: cannot read the letter rows"
        self.letter_ids = self._letter_ids()
        # prompted rows only (cfg answer_prefill): the class logit = logsumexp over the letter's token variants ("A", " A")
        self.prefill = PREFILL if cfg.get("answer_prefill") else ""
        self.variant_ids = self._variant_ids() if self.prefill else None
        self.logit_scale = float(getattr(self.base.config, "logit_scale", None) or 1.0)  # Cohere/Aya scale their logits
        if cfg.get("slim_head") and not getattr(self.base.config, "tie_word_embeddings", False):
            self._slim_head()  # keep only the 4 letter rows of lm_head (frees vocab x hidden fp16; needed for 14B on a T4)
        self.template_mode = "chat"
        self.set_exemplars([])
        self.model = None  # peft model while an adapter is attached
        self.tokens_seen = 0

    def _slim_head(self):
        torch = self.torch
        old = self.base.lm_head
        w = old.weight[self.letter_ids].detach().clone()
        new = torch.nn.Linear(w.shape[1], 4, bias=False, device=w.device, dtype=w.dtype)
        new.weight.data.copy_(w); new.weight.requires_grad_(False)
        self.base.lm_head = new
        self.letter_ids = [0, 1, 2, 3]
        del old
        gc.collect(); torch.cuda.empty_cache()

    def set_exemplars(self, exemplars: list[tuple[str, str, str]]):
        """Fixed few-shot exemplars (text1, text2, label) chosen from TRAINING rows; [] = zero-shot / fine-tuning prompt.
        The prompt prefix is the same for every evaluated instance of a job."""
        self.prefix = None
        if getattr(self.tok, "chat_template", None):
            for merge_system in (False, True):  # some templates (e.g. older Mistral) reject a system turn: merge it into the first user turn
                try:
                    pre = self.tok.apply_chat_template(chat_messages(exemplars, merge_system=merge_system, prefill=self.prefill),
                                                       tokenize=False, add_generation_prompt=True) + self.prefill
                except Exception as e:  # noqa: BLE001
                    print(f"chat template refused (merge_system={merge_system}): {e!r}", flush=True)
                    continue
                if "@@PH@@" in pre:
                    self.prefix, self.template_mode = pre, "chat_merged" if merge_system else "chat"
                    break
        if self.prefix is None:  # base model without a chat template
            self.prefix, self.template_mode = plain_prompt(exemplars), "plain"
            print("FALLBACK: no usable chat template; plain-text prompt", flush=True)
        assert "@@PH@@" in self.prefix

    def _variant_ids(self) -> list[list[int]]:
        out = []
        for c in LETTERS:
            v = {self.tok.encode(" " + c, add_special_tokens=False)[-1]}
            e = self.tok.encode(c, add_special_tokens=False)
            if len(e) == 1:
                v.add(e[0])
            out.append(sorted(v))
        flat = [i for v in out for i in v]
        assert len(flat) == len(set(flat)), out
        return out

    def _last_hidden(self, units):
        torch = self.torch
        enc = self._encode(units)
        mask = enc["attention_mask"]
        pos = (mask.cumsum(-1) - 1).clamp(min=0)  # left padding must not shift positions
        self.tokens_seen += int(mask.numel())
        inner = self.model.base_model.model if self.model is not None else self.base  # CausalLM (under peft when an adapter is attached)
        with torch.autocast("cuda", dtype=torch.float16):
            h = inner.model(input_ids=enc["input_ids"], attention_mask=mask, position_ids=pos).last_hidden_state[:, -1]
        return h, inner

    def answer_mass(self, rows, bs: int = 4) -> float | None:
        """Mean full-vocabulary probability mass on the valid answer tokens at the answer position (None if lm_head is slimmed).
        Prompted rows must have >= 0.5 (hardening brief rule 6); c3-r1 read the letter without checking this."""
        torch = self.torch
        if self.cfg.get("slim_head"):
            return None
        valid = [i for v in self.variant_ids for i in v] if self.variant_ids else list(self.letter_ids)
        masses = []
        (self.model if self.model is not None else self.base).eval()
        with torch.no_grad():
            for i in range(0, len(rows), bs):
                h, inner = self._last_hidden([(r["text1"], r["text2"]) for r in rows[i:i + bs]])
                z = (inner.lm_head(h.to(inner.lm_head.weight.dtype)).float()) * self.logit_scale
                lp = torch.log_softmax(z, -1)
                masses += lp[:, valid].exp().sum(-1).cpu().tolist()
        return float(np.mean(masses)) if masses else None

    def _letter_ids(self) -> list[int]:
        ids = []
        for c in LETTERS:
            e = self.tok.encode(c, add_special_tokens=False)
            if len(e) != 1:
                e = self.tok.encode(" " + c, add_special_tokens=False)[-1:]
            ids.append(e[0])
        assert len(set(ids)) == 4, ids
        return ids

    # ------------------------------------------------------------------ adapter lifecycle
    def _attach(self, seed: int):
        from peft import LoraConfig, get_peft_model
        c = self.cfg
        self.torch.manual_seed(seed)
        lcfg = LoraConfig(r=c["lora_r"], lora_alpha=c["lora_alpha"], lora_dropout=c["lora_dropout"], target_modules=c["lora_target"], task_type="CAUSAL_LM")
        self.model = get_peft_model(self.base, lcfg)
        for p in self.model.parameters():
            if p.requires_grad:
                p.data = p.data.float()  # fp32 adapter (GradScaler needs fp32 grads); base stays fp16/nf4

    def save_adapter(self, path) -> list[str]:
        """FF: write the attached LoRA adapter (fp32 weights as trained; never the base) with peft's save_pretrained."""
        if self.model is None:
            raise RuntimeError("no adapter attached")
        self.model.save_pretrained(str(path), safe_serialization=True)
        return sorted(p.name for p in Path(path).iterdir())

    def load_adapter(self, path):
        """FF: attach a saved adapter for prediction; LoRA weights in fp32 exactly as during training (`_attach`)."""
        from peft import PeftModel
        if self.model is not None:
            self.release_adapter()
        self.model = PeftModel.from_pretrained(self.base, str(path), is_trainable=False)
        n = 0
        for name, p in self.model.named_parameters():
            if "lora_" in name:
                p.data = p.data.float(); n += 1
        if n == 0:
            raise RuntimeError(f"adapter at {path} attached no lora weights")
        self.model.eval()
        return n

    def release_adapter(self):
        if self.model is None:
            self._empty()
            return
        try:
            self.base = self.model.unload()  # removes the lora layers, returns the untouched base
            if any("lora_" in n for n, _ in self.base.named_parameters()):
                raise RuntimeError("lora layers still present after unload")
        except Exception as e:  # noqa: BLE001  (API drift): rebuild the base from scratch
            print(f"adapter unload failed ({e!r}); reloading base", flush=True)
            self.base = None
            self._reload()
        self.model = None
        self._empty()

    def _reload(self):
        saved = self.cfg
        self.model = None  # drop every reference to the old base first, else the 7B model sits on the GPU twice
        self.base = None
        self._empty()
        self.__init__(saved)

    def recover(self):  # after an OOM: drop the half-trained adapter and cached blocks
        self.release_adapter()

    def _empty(self):
        gc.collect()
        self.torch.cuda.empty_cache()

    # ------------------------------------------------------------------ forward
    def _encode(self, units: list[tuple[str, str]]):
        c = self.cfg
        texts = []
        for t1, t2 in units:
            t1 = clip_phrase(lambda s: self.tok.encode(s, add_special_tokens=False), t1, c["max_phrase_tokens"])
            t2 = clip_phrase(lambda s: self.tok.encode(s, add_special_tokens=False), t2, c["max_phrase_tokens"])
            texts.append(self.prefix.replace("@@PH@@", build_user(t1, t2)))
        enc = self.tok(texts, return_tensors="pt", padding=True, truncation=False, add_special_tokens=False).to("cuda")
        return enc

    def _logits(self, units: list[tuple[str, str]]):
        torch = self.torch
        h, inner = self._last_hidden(units)
        if self.variant_ids:  # prompted rows: logsumexp over each letter's token variants
            flat = [i for v in self.variant_ids for i in v]
            z = (h.float() @ inner.lm_head.weight[flat].float().T) * self.logit_scale
            cols, k = [], 0
            for v in self.variant_ids:
                cols.append(torch.logsumexp(z[:, k:k + len(v)], -1)); k += len(v)
            return torch.stack(cols, -1)
        w = inner.lm_head.weight[self.letter_ids]
        return (h.float() @ w.float().T) * self.logit_scale  # logit_scale = 1 for Qwen/Llama/Mistral (C2 numerics unchanged)

    # ------------------------------------------------------------------ train / predict
    def train(self, fit_rows, cfg, seed, lr_scale, micro):
        torch = self.torch
        self.cfg = cfg = dict(self.cfg, **{k: v for k, v in cfg.items() if k != "model"})
        random.seed(seed); np.random.seed(seed)
        if self.model is not None:  # a previous job died with its adapter attached
            self.release_adapter()
        self._attach(seed)
        self.model.train()
        units = training_units(fit_rows)
        acc = max(1, cfg["batch_units"] // micro)  # effective batch stays batch_units whatever the micro-batch
        per_epoch = math.ceil(len(units) / (micro * acc))
        total = cfg["max_steps"] or cfg["epochs"] * per_epoch
        warm = max(1, int(cfg["warmup"] * total))
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg["lr"] * lr_scale, weight_decay=cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, 1 - s / total))
        scaler = torch.amp.GradScaler("cuda")
        rng, step, micro_n, losses = random.Random(seed), 0, 0, []
        self.tokens_seen = 0
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        while step < total:
            order = list(range(len(units))); rng.shuffle(order)
            for i in range(0, len(order), micro):
                if step >= total:
                    break
                batch = [units[j] if rng.random() < 0.5 else flip(units[j]) for j in order[i:i + micro]]  # swap augmentation, training only
                y = torch.tensor([CLASSES.index(lab) for _, _, lab in batch], device="cuda")
                loss = torch.nn.functional.cross_entropy(self._logits([(a, b) for a, b, _ in batch]), y) / acc
                scaler.scale(loss).backward(); micro_n += 1; losses.append(float(loss) * acc)
                if micro_n % acc == 0:
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        dt = time.time() - t0
        del opt, scaler
        self.model.eval()
        tail = losses[-max(1, len(losses) // 5):]
        return dict(steps=step, train_units=len(units), train_seconds=round(dt, 1), train_tok_per_s=round(self.tokens_seen / max(dt, 1e-9)),
                    loss_first=round(float(np.mean(losses[:max(1, len(losses) // 5)])), 4), loss_last=round(float(np.mean(tail)), 4),
                    peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))

    def proba(self, rows, bs: int | None = None) -> np.ndarray:
        """Softmax over the four letters, one prompt per row; reads text1/text2 only. `bs` = 1 is the submission path (FF): no
        padding, so no two instances ever share a forward pass."""
        torch, out, bs = self.torch, [], bs or self.cfg.get("eval_batch", 16)
        (self.model if self.model is not None else self.base).eval()
        with torch.no_grad():
            for i in range(0, len(rows), bs):
                z = self._logits([(r["text1"], r["text2"]) for r in rows[i:i + bs]])
                out.append(torch.softmax(z, -1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 4))
