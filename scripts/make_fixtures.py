#!/usr/bin/env python3
"""Generate tiny random checkpoints into fixtures/ (gitignored) for live parity tests."""

from __future__ import annotations

import pathlib
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "fixtures"


def make_qwen3_tiny() -> pathlib.Path:
    """Tiny GQA Qwen3 with head_dim != hidden_size/n_heads, untied embeddings, bf16 weights."""
    out_dir = FIXTURES / "qwen3_tiny"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,  # 4 * 32 = 128 != hidden_size (64)
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=512,
        attention_bias=False,
        tie_word_embeddings=False,
        hidden_act="silu",
    )
    model = Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    # Give norm weights non-trivial variation around 1.0 so norm bugs cannot hide
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.copy_((1.0 + 0.1 * torch.randn_like(param.float())).to(torch.bfloat16))
    model.save_pretrained(out_dir, safe_serialization=True)
    return out_dir


def make_qwen3_tiny_tied() -> pathlib.Path:
    """Tiny Qwen3 with tied embeddings, attention_bias=True, and f32 weights."""
    out_dir = FIXTURES / "qwen3_tiny_tied"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(123)

    cfg = Qwen3Config(
        vocab_size=192,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        max_position_embeddings=256,
        attention_bias=True,
        tie_word_embeddings=True,
        hidden_act="silu",
    )
    model = Qwen3ForCausalLM(cfg).to(torch.float32)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "bias" in name:
                param.copy_(0.05 * torch.randn_like(param))
            elif "norm" in name:
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
    model.save_pretrained(out_dir, safe_serialization=True)
    return out_dir


def main() -> None:
    p1 = make_qwen3_tiny()
    p2 = make_qwen3_tiny_tied()
    print(f"Generated fixtures:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main()
