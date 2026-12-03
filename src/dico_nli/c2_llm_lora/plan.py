"""Time and memory arithmetic for C2 (pure python; the same numbers are written out in cycles.md)."""
from __future__ import annotations

import math


def weights_gb(n_params_b: float, embed_params_b: float, bits: int = 4) -> float:
    """Frozen base: quantised body + fp16 embedding and lm_head (kept unquantised). Params in billions."""
    body = n_params_b - 2 * embed_params_b
    return body * bits / 8 * 1.07 + 2 * embed_params_b * 2  # 1.07: nf4 block constants incl. double quant


def lora_gb(trainable_m: float) -> float:
    """fp32 weights + grads + Adam m,v = 16 bytes per trainable parameter (millions in, GB out)."""
    return trainable_m * 16 / 1000


def lora_params_m(layers=28, d=3584, kv=512, ff=18944, r=16) -> float:
    per = 2 * r * (d + d) + 2 * r * (d + kv) + 3 * r * (d + ff)  # q,o | k,v | gate,up,down
    return layers * per / 1e6


def activations_gb(micro: int, seq: int, layers=28, d=3584, ff=18944) -> float:
    """Gradient checkpointing: one fp16 hidden state per layer boundary + one recomputed layer (MLP intermediates x3) + slack."""
    tok = micro * seq
    return (tok * d * 2 * layers + tok * ff * 2 * 3) / 1e9 + 0.3


def steps_per_job(units: int, epochs: int, micro: int, accum: int) -> int:
    return epochs * math.ceil(units / (micro * accum))


def job_seconds(units: int, epochs: int, mean_seq: float, tok_per_s: float, n_eval: int, eval_speedup: float = 3.0, overhead_s: float = 30.0) -> float:
    """Train tokens (fwd + recomputed fwd + bwd, padded) at the measured training tok/s, eval forward-only at ~3x that speed."""
    train = units * epochs * mean_seq / tok_per_s
    return train + n_eval * mean_seq / (tok_per_s * eval_speedup) + overhead_s


def session_hours(jobs: int, sec_per_job: float, ngpu: int = 2, fixed_h: float = 0.4) -> dict:
    gpu_h = jobs * sec_per_job / 3600
    return dict(gpu_h=round(gpu_h, 2), wall_h=round(gpu_h / ngpu + fixed_h, 2))
