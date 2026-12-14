"""Live parity tests for Gemma 3 (tiny + optional real 270m) and Gemma 4 (12B-tiny & E2B-tiny)."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM
from transformers.models.gemma3.modeling_gemma3 import apply_rotary_pos_emb as gemma3_apply_rope
from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb as gemma4_apply_rope
from transformers.models.gemma4_unified.modeling_gemma4_unified import (
    apply_rotary_pos_emb as gemma4u_apply_rope,
)

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import melatonin  # noqa: E402
from _parity_helpers import (  # noqa: E402
    check_greedy_parity,
    check_kv_or_recurrent_decode_parity,
    compare_site_dicts,
    ensure_fixture,
    find_hf_snapshot,
    run_hf_logits,
    run_melatonin_all_sites,
)


def _capture_gemma_sites(
    hf_model: torch.nn.Module,
    input_ids: torch.Tensor,
    family: str,
) -> dict[str, np.ndarray]:
    captured: dict[str, np.ndarray] = {}
    handles: list[Any] = []
    stack = hf_model.model
    cfg = hf_model.config
    n_heads = cfg.num_attention_heads

    def save(name: str, tensor: torch.Tensor) -> None:
        captured[name] = tensor.detach().cpu().float().numpy()

    handles.append(stack.embed_tokens.register_forward_hook(lambda m, i, o: save("embed", o)))
    handles.append(stack.norm.register_forward_hook(lambda m, i, o: save("norm_final", o)))

    rope_cs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    handles.append(
        stack.rotary_emb.register_forward_hook(
            lambda m, args, kwargs, o: rope_cs.__setitem__(
                args[2] if len(args) > 2 else kwargs.get("layer_type", "full_attention"), o
            ),
            with_kwargs=True,
        )
    )
    if hasattr(stack, "rotary_emb_local"):
        handles.append(stack.rotary_emb_local.register_forward_hook(lambda m, i, o: rope_cs.__setitem__("sliding_attention", o)))

    for l, layer in enumerate(stack.layers):
        handles.append(layer.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.resid_pre", args[0])))
        handles.append(layer.input_layernorm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.ln1.out", o)))

        sa = layer.self_attn
        is_kv_shared = bool(getattr(sa, "is_kv_shared_layer", False))
        hd = sa.head_dim
        if hasattr(sa, "k_proj") and sa.k_proj is not None:
            n_kv = sa.k_proj.out_features // hd
        else:
            n_kv = getattr(sa, "num_key_value_heads", getattr(cfg, "num_key_value_heads", n_heads))

        if family == "gemma3":
            # Gemma3 transposes to [B, H, T, hd] BEFORE q_norm/k_norm
            handles.append(sa.q_norm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.attn.q", o.transpose(1, 2))))
            handles.append(sa.k_norm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.attn.k", o.transpose(1, 2))))
            handles.append(
                sa.v_proj.register_forward_hook(
                    lambda m, i, o, l=l, n_kv=n_kv, hd=hd: save(
                        f"blocks.{l}.attn.v", o.view(*o.shape[:-1], n_kv, hd)
                    )
                )
            )
        else:
            handles.append(sa.q_norm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.attn.q", o)))
            if not is_kv_shared:
                handles.append(sa.k_norm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.attn.k", o)))
                if hasattr(sa, "v_norm") and sa.v_norm is not None:
                    handles.append(sa.v_norm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.attn.v", o)))
                else:
                    handles.append(
                        sa.v_proj.register_forward_hook(
                            lambda m, i, o, l=l, n_kv=n_kv, hd=hd: save(
                                f"blocks.{l}.attn.v", o.view(*o.shape[:-1], n_kv, hd)
                            )
                        )
                    )

        handles.append(sa.o_proj.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.attn.z", args[0])))

        def cap_attn(m, args, out, l=l):
            attn_out, attn_weights = out
            save(f"blocks.{l}.attn.proj", attn_out)
            if attn_weights is not None:
                save(f"blocks.{l}.attn.pattern", attn_weights)

        handles.append(sa.register_forward_hook(cap_attn))
        handles.append(layer.post_attention_layernorm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.attn.out", o)))

        handles.append(layer.pre_feedforward_layernorm.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.resid_mid", args[0])))
        handles.append(layer.pre_feedforward_layernorm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.ln2.out", o)))
        handles.append(layer.mlp.gate_proj.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.mlp.gate", o)))
        handles.append(layer.mlp.up_proj.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.mlp.up", o)))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.mlp.act", args[0])))
        handles.append(layer.mlp.down_proj.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.mlp.proj", o)))
        handles.append(layer.post_feedforward_layernorm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.mlp.out", o)))

        if getattr(layer, "hidden_size_per_layer_input", 0):
            handles.append(layer.post_per_layer_input_norm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.ple.out", o)))

        handles.append(
            layer.register_forward_hook(
                lambda m, i, o, l=l: save(f"blocks.{l}.resid_post", o[0] if isinstance(o, tuple) else o)
            )
        )

    try:
        with torch.no_grad():
            out = hf_model(input_ids=input_ids, output_attentions=True, use_cache=False)
            save("logits", out.logits)
    finally:
        for h in handles:
            h.remove()

    with torch.no_grad():
        for l, layer in enumerate(stack.layers):
            sa = layer.self_attn
            lt = cfg.layer_types[l] if getattr(cfg, "layer_types", None) else "full_attention"
            cos, sin = rope_cs[lt]
            if cos.ndim == 4 and cos.shape[1] == 1:
                cos = cos.squeeze(1)
                sin = sin.squeeze(1)
            q = torch.from_numpy(captured[f"blocks.{l}.attn.q"]).transpose(1, 2)
            is_kv_shared = bool(getattr(sa, "is_kv_shared_layer", False))
            if family == "gemma3":
                k = torch.from_numpy(captured[f"blocks.{l}.attn.k"]).transpose(1, 2)
                q_rot, k_rot = gemma3_apply_rope(q, k, cos, sin)
                captured[f"blocks.{l}.attn.q_rot"] = q_rot.transpose(1, 2).contiguous().numpy()
                captured[f"blocks.{l}.attn.k_rot"] = k_rot.transpose(1, 2).contiguous().numpy()
            else:
                apply_fn = gemma4_apply_rope if family == "gemma4" else gemma4u_apply_rope
                q_rot = apply_fn(q, cos, sin)
                captured[f"blocks.{l}.attn.q_rot"] = q_rot.transpose(1, 2).contiguous().numpy()
                if not is_kv_shared:
                    k = torch.from_numpy(captured[f"blocks.{l}.attn.k"]).transpose(1, 2)
                    k_rot = apply_fn(k, cos, sin)
                    captured[f"blocks.{l}.attn.k_rot"] = k_rot.transpose(1, 2).contiguous().numpy()

    return captured


def _check_gemma_fixture(fixture_name: str, family: str, tokens: list[int]) -> None:
    path = ensure_fixture(fixture_name)
    hf_model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    lp_model = melatonin.Model.load(str(path))

    hf_sites = _capture_gemma_sites(hf_model, torch.tensor([tokens], dtype=torch.long), family=family)
    _, lp_sites = run_melatonin_all_sites(lp_model, tokens)
    compare_site_dicts(hf_sites, lp_sites, max_abs_tol=1e-4, min_cos_tol=0.99999, label=fixture_name)

    check_kv_or_recurrent_decode_parity(lp_model, tokens, label=fixture_name, max_abs_tol=1e-4)
    check_greedy_parity(hf_model, lp_model, tokens[:4], steps=16, label=fixture_name)

    # Hook parity: residual add + neuron ablation
    vec = np.linspace(-0.15, 0.15, hf_model.config.hidden_size, dtype=np.float32)
    h = hf_model.model.layers[1].register_forward_pre_hook(
        lambda m, args: (args[0] + torch.from_numpy(vec).view(1, 1, -1),) + args[1:]
    )
    try:
        hf_add = run_hf_logits(hf_model, tokens)
    finally:
        h.remove()
    hp = melatonin.HookProgram()
    hp.add("blocks.1.resid_pre", vec, scale=1.0)
    lp_add = np.asarray(lp_model.forward(tokens, hooks=hp).logits)
    assert float(np.max(np.abs(hf_add - lp_add))) < 1e-4


def test_gemma3_tiny_parity() -> None:
    _check_gemma_fixture("gemma3_tiny", "gemma3", tokens=[5, 19, 44, 128, 7, 91, 200, 12])


def test_gemma3_270m_real_parity() -> None:
    snap = find_hf_snapshot("google/gemma-3-270m")
    if snap is None or not (snap / "config.json").exists():
        pytest.skip("google/gemma-3-270m snapshot is missing config.json in HF cache")
    hf_model = AutoModelForCausalLM.from_pretrained(
        snap, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    lp_model = melatonin.Model.load(str(snap))
    tokens = [2, 818, 5279, 529, 6081, 563]
    hf_sites = _capture_gemma_sites(hf_model, torch.tensor([tokens], dtype=torch.long), family="gemma3")
    _, lp_sites = run_melatonin_all_sites(lp_model, tokens)
    compare_site_dicts(hf_sites, lp_sites, max_abs_tol=3e-3, rel_tol=1e-5, min_cos_tol=0.9999, label="gemma-3-270m")
    check_kv_or_recurrent_decode_parity(lp_model, tokens, label="gemma-3-270m", max_abs_tol=2e-3)
    check_greedy_parity(hf_model, lp_model, tokens, steps=32, label="gemma-3-270m")


def test_gemma4_12b_tiny_parity() -> None:
    _check_gemma_fixture("gemma4_12b_tiny", "gemma4u", tokens=[4, 21, 58, 133, 9, 84, 175, 16])


def test_gemma4_e2b_tiny_parity() -> None:
    _check_gemma_fixture("gemma4_e2b_tiny", "gemma4", tokens=[8, 31, 63, 144, 15, 79, 205, 19])
