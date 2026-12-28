#!/usr/bin/env python3
"""Generate tiny random checkpoints into fixtures/ (gitignored) for live parity tests."""

from __future__ import annotations

import json
import os
import pathlib

import torch
from transformers import (
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    Gemma4ForCausalLM,
    Gemma4TextConfig,
    Gemma4UnifiedForCausalLM,
    Gemma4UnifiedTextConfig,
    Olmo3Config,
    Olmo3ForCausalLM,
    OlmoHybridConfig,
    OlmoHybridForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
    Qwen3_5ForCausalLM,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
)

os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "fixtures"
HF_HUB = pathlib.Path.home() / ".cache" / "huggingface" / "hub"


def _find_cached_snapshot(repo_id: str) -> pathlib.Path | None:
    slug = "models--" + repo_id.replace("/", "--")
    snaps = sorted((HF_HUB / slug / "snapshots").glob("*"))
    return snaps[-1] if snaps else None


def _randomize_norms(model: torch.nn.Module, zero_centered: bool = False) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name and param.ndim == 1:
                if zero_centered and "linear_attn" not in name:
                    param.copy_(0.1 * torch.randn_like(param.float()).to(param.dtype))
                else:
                    param.copy_((1.0 + 0.1 * torch.randn_like(param.float())).to(param.dtype))
            elif "layer_scalar" in name:
                param.copy_(torch.tensor([0.85], dtype=param.dtype))


def _randomize_moe_weights(model: torch.nn.Module) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "gate.weight" in name or "gate_up_proj" in name or "down_proj" in name:
                if param.abs().max().item() == 0.0:
                    param.copy_(0.05 * torch.randn_like(param.float()).to(param.dtype))


def make_qwen3_tiny() -> pathlib.Path:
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
        head_dim=32,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=512,
        attention_bias=False,
        tie_word_embeddings=False,
        hidden_act="silu",
    )
    model = Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    _randomize_norms(model)
    model.save_pretrained(out_dir, safe_serialization=True)
    return out_dir


def make_qwen3_tiny_tied() -> pathlib.Path:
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
    _randomize_norms(model)
    model.save_pretrained(out_dir, safe_serialization=True)
    return out_dir


def make_qwen3_5_tiny() -> pathlib.Path:
    out_dir = FIXTURES / "qwen3_5_tiny"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(201)
    cfg = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rms_norm_eps=1e-6,
        max_position_embeddings=512,
        layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention"],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        tie_word_embeddings=True,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [1, 1, 2],
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
        },
    )
    model = Qwen3_5ForCausalLM(cfg).to(torch.bfloat16)
    _randomize_norms(model, zero_centered=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    return out_dir


def make_qwen3_moe_tiny() -> pathlib.Path:
    """Shrunk from cached Qwen/Qwen3-30B-A3B config."""
    out_dir = FIXTURES / "qwen3_moe_tiny"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(202)
    snap = _find_cached_snapshot("Qwen/Qwen3-30B-A3B")
    base = json.loads((snap / "config.json").read_text()) if snap and (snap / "config.json").exists() else {}
    cfg = Qwen3MoeConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=6,
        num_experts_per_tok=2,
        decoder_sparse_step=base.get("decoder_sparse_step", 1),
        norm_topk_prob=base.get("norm_topk_prob", True),
        rms_norm_eps=base.get("rms_norm_eps", 1e-6),
        rope_theta=base.get("rope_theta", 1000000.0),
        tie_word_embeddings=False,
    )
    model = Qwen3MoeForCausalLM(cfg).to(torch.float32)
    _randomize_norms(model)
    _randomize_moe_weights(model)
    model.save_pretrained(out_dir, safe_serialization=True)
    return out_dir


def make_qwen3_5_moe_tiny() -> pathlib.Path:
    """Shrunk from cached Qwen/Qwen3.5-35B-A3B config."""
    out_dir = FIXTURES / "qwen3_5_moe_tiny"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(203)
    cfg = Qwen3_5MoeTextConfig(
        vocab_size=256,
        hidden_size=64,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=6,
        num_experts_per_tok=2,
        layer_types=["linear_attention", "full_attention"],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [1, 1, 2],
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
        },
    )
    model = Qwen3_5MoeForCausalLM(cfg).to(torch.float32)
    _randomize_norms(model, zero_centered=True)
    _randomize_moe_weights(model)
    model.save_pretrained(out_dir, safe_serialization=True)
    return out_dir


def make_olmo_hybrid_tiny() -> pathlib.Path:
    """Shrunk from cached allenai/Olmo-Hybrid-7B config."""
    out_dir = FIXTURES / "olmo_hybrid_tiny"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(204)
    snap = _find_cached_snapshot("allenai/Olmo-Hybrid-7B")
    base = json.loads((snap / "config.json").read_text()) if snap and (snap / "config.json").exists() else {}
    cfg = OlmoHybridConfig(
        vocab_size=256,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        layer_types=["linear_attention", "full_attention", "linear_attention"],
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=base.get("linear_conv_kernel_dim", 4),
        linear_allow_neg_eigval=base.get("linear_allow_neg_eigval", True),
        rms_norm_eps=base.get("rms_norm_eps", 1e-6),
        tie_word_embeddings=False,
        rope_parameters={"rope_theta": None},
    )
    model = OlmoHybridForCausalLM(cfg).to(torch.float32)
    _randomize_norms(model)
    model.save_pretrained(out_dir, safe_serialization=True)
    return out_dir


def make_olmicro_tiny() -> pathlib.Path | None:
    try:
        from neuron_lens.models.custom.olmicro import OlmicroConfig, OlmicroForCausalLM
    except ImportError:
        return None

    out_dir = FIXTURES / "olmicro_tiny"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(205)
    cfg = OlmicroConfig(
        vocab_size=256,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        layer_types=["linear_attention", "full_attention", "linear_attention"],
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        linear_allow_neg_eigval=True,
        embed_scale=8.0,
        embedding_norm_eps=1e-6,
        rms_norm_eps=1e-6,
        use_attention_gate=True,
        use_head_qk_norm=True,
        tie_word_embeddings=False,
    )
    model = OlmicroForCausalLM(cfg).to(torch.float32)
    _randomize_norms(model)
    model.save_pretrained(out_dir, safe_serialization=True)
    return out_dir


def make_sprout_tiny() -> pathlib.Path | None:
    try:
        from sprout.hf import SproutConfig, SproutForCausalLM
    except ImportError:
        return None

    # The head sizes are the real model's, so the kernels made for them run too. Three cells of
    # two layers, the last one short.
    out_dir = FIXTURES / "sprout_tiny"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(211)
    cfg = SproutConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=128,
        linear_value_head_dim=64,
        routing_block_size=2,
        max_position_embeddings=512,
        dtype="float32",
    )
    model = SproutForCausalLM(cfg).to(torch.float32)
    _randomize_norms(model)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "router" in name:
                param.copy_(torch.randn_like(param) * (0.3 if name.endswith("query") else 0.8))
            elif name.endswith("qk_bilinear"):
                param.add_(0.05 * torch.randn_like(param))
            elif name.endswith("_scale"):
                param.copy_(1.0 + 0.5 * torch.randn(()))
            elif name.endswith("q_norm.weight"):
                param.add_(0.2 * torch.randn_like(param))
    model.save_pretrained(out_dir, safe_serialization=True)
    return out_dir


def make_olmo3_tiny() -> pathlib.Path:
    """Shrunk from cached allenai/Olmo-3-1025-7B config (YaRN + sliding window + full-width QK norm)."""
    out_dir = FIXTURES / "olmo3_tiny"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(206)
    snap = _find_cached_snapshot("allenai/Olmo-3-1025-7B")
    base = json.loads((snap / "config.json").read_text()) if snap and (snap / "config.json").exists() else {}
    rs = base.get(
        "rope_scaling",
        {
            "attention_factor": 1.2079441541679836,
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 8.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "yarn",
        },
    )
    cfg = Olmo3Config(
        vocab_size=256,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["sliding_attention", "full_attention", "sliding_attention"],
        sliding_window=4,
        rms_norm_eps=base.get("rms_norm_eps", 1e-6),
        rope_theta=base.get("rope_theta", 500000),
        rope_scaling=rs,
        max_position_embeddings=65536,
        tie_word_embeddings=False,
    )
    model = Olmo3ForCausalLM(cfg).to(torch.float32)
    _randomize_norms(model)
    model.save_pretrained(out_dir, safe_serialization=True)
    return out_dir


def make_gemma3_tiny() -> pathlib.Path:
    out_dir = FIXTURES / "gemma3_tiny"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(207)
    cfg = Gemma3TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        query_pre_attn_scalar=32,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention", "sliding_attention"],
        rms_norm_eps=1e-6,
        attn_logit_softcapping=50.0,
        final_logit_softcapping=30.0,
        tie_word_embeddings=True,
    )
    model = Gemma3ForCausalLM(cfg).to(torch.float32)
    _randomize_norms(model, zero_centered=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    return out_dir


def make_gemma4_12b_tiny() -> pathlib.Path:
    """Shrunk from cached google/gemma-4-12B real config.json, preserving all text_config options."""
    out_dir = FIXTURES / "gemma4_12b_tiny"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(208)
    snap = _find_cached_snapshot("google/gemma-4-12B")
    tc = json.loads((snap / "config.json").read_text())["text_config"] if snap and (snap / "config.json").exists() else {}
    tc = dict(tc)
    tc.update(
        vocab_size=256,
        vocab_size_per_layer_input=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=16,
        global_head_dim=32,
        sliding_window=4,
        layer_types=["sliding_attention", "sliding_attention", "full_attention", "full_attention"],
    )
    tc.pop("model_type", None)
    cfg = Gemma4UnifiedTextConfig(**tc)
    model = Gemma4UnifiedForCausalLM(cfg).to(torch.float32)
    _randomize_norms(model)
    with torch.no_grad():
        for i, layer in enumerate(model.model.layers):
            layer.layer_scalar.fill_(0.8 + 0.05 * i)
    model.save_pretrained(out_dir, safe_serialization=True)
    return out_dir


def make_gemma4_e2b_tiny() -> pathlib.Path:
    """Shrunk from cached google/gemma-4-E2B real config.json, preserving all text_config options."""
    out_dir = FIXTURES / "gemma4_e2b_tiny"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(209)
    snap = _find_cached_snapshot("google/gemma-4-E2B")
    tc = json.loads((snap / "config.json").read_text())["text_config"] if snap and (snap / "config.json").exists() else {}
    tc = dict(tc)
    tc.update(
        vocab_size=256,
        vocab_size_per_layer_input=256,
        hidden_size=64,
        intermediate_size=96,
        hidden_size_per_layer_input=16,
        num_hidden_layers=5,
        num_kv_shared_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=32,
        sliding_window=4,
        layer_types=[
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
    )
    tc.pop("model_type", None)
    tc.pop("dtype", None)
    cfg = Gemma4TextConfig(**tc)
    model = Gemma4ForCausalLM(cfg).to(torch.float32)
    _randomize_norms(model)
    with torch.no_grad():
        for i, layer in enumerate(model.model.layers):
            layer.layer_scalar.fill_(0.9 - 0.04 * i)
    model.save_pretrained(out_dir, safe_serialization=True)
    return out_dir


def _make_cached_real_wrapper(repo_id: str, fixture_name: str, fallback_config: dict) -> pathlib.Path | None:
    """Wrap a cached HF snapshot whose model.safetensors is present but config.json is missing."""
    snap = _find_cached_snapshot(repo_id)
    if snap is None or not (snap / "model.safetensors").exists():
        return None
    if (snap / "config.json").exists():
        return snap
    out_dir = FIXTURES / fixture_name
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_link = out_dir / "model.safetensors"
    if not weights_link.exists() and not weights_link.is_symlink():
        weights_link.symlink_to((snap / "model.safetensors").resolve())
    (out_dir / "config.json").write_text(json.dumps(fallback_config, indent=2) + "\n")
    return out_dir


def make_real_pythia_70m_wrapper() -> pathlib.Path | None:
    return _make_cached_real_wrapper(
        "EleutherAI/pythia-70m",
        "real_pythia_70m",
        {
            "architectures": ["GPTNeoXForCausalLM"],
            "bos_token_id": 0,
            "eos_token_id": 0,
            "hidden_act": "gelu",
            "hidden_size": 512,
            "initializer_range": 0.02,
            "intermediate_size": 2048,
            "layer_norm_eps": 1e-5,
            "max_position_embeddings": 2048,
            "model_type": "gpt_neox",
            "num_attention_heads": 8,
            "num_hidden_layers": 6,
            "rotary_emb_base": 10000,
            "rotary_pct": 0.25,
            "tie_word_embeddings": False,
            "torch_dtype": "float16",
            "use_cache": True,
            "use_parallel_residual": True,
            "vocab_size": 50304,
        },
    )


def make_real_gpt2_wrapper() -> pathlib.Path | None:
    return _make_cached_real_wrapper(
        "openai-community/gpt2",
        "real_gpt2",
        {
            "activation_function": "gelu_new",
            "architectures": ["GPT2LMHeadModel"],
            "attn_pdrop": 0.1,
            "bos_token_id": 50256,
            "embd_pdrop": 0.1,
            "eos_token_id": 50256,
            "initializer_range": 0.02,
            "layer_norm_epsilon": 1e-5,
            "model_type": "gpt2",
            "n_ctx": 1024,
            "n_embd": 768,
            "n_head": 12,
            "n_layer": 12,
            "n_positions": 1024,
            "resid_pdrop": 0.1,
            "vocab_size": 50257,
        },
    )


def main() -> None:
    made = [
        make_qwen3_tiny(),
        make_qwen3_tiny_tied(),
        make_qwen3_5_tiny(),
        make_qwen3_moe_tiny(),
        make_qwen3_5_moe_tiny(),
        make_olmo_hybrid_tiny(),
        make_olmicro_tiny(),
        make_sprout_tiny(),
        make_olmo3_tiny(),
        make_gemma3_tiny(),
        make_gemma4_12b_tiny(),
        make_gemma4_e2b_tiny(),
        make_real_pythia_70m_wrapper(),
        make_real_gpt2_wrapper(),
    ]
    print("Generated fixtures:")
    for p in made:
        if p is not None:
            print(f"  {p}")


if __name__ == "__main__":
    main()
