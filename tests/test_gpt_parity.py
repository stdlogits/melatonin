"""Live parity tests for GPT-NeoX (real EleutherAI/pythia-70m) and GPT-2 (real openai-community/gpt2)."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM
from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb as neox_apply_rope

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import melatonin  # noqa: E402
from _parity_helpers import (  # noqa: E402
    check_greedy_parity,
    check_kv_or_recurrent_decode_parity,
    compare_site_dicts,
    cos_sim,
    resolve_real_checkpoint,
    run_hf_logits,
    run_melatonin_all_sites,
)


def _capture_pythia_sites(hf_model: torch.nn.Module, input_ids: torch.Tensor) -> dict[str, np.ndarray]:
    captured: dict[str, np.ndarray] = {}
    handles: list[Any] = []
    stack = hf_model.gpt_neox
    cfg = hf_model.config
    n_heads = cfg.num_attention_heads
    hd = cfg.hidden_size // n_heads

    def save(name: str, tensor: torch.Tensor) -> None:
        captured[name] = tensor.detach().cpu().float().numpy()

    handles.append(stack.embed_in.register_forward_hook(lambda m, i, o: save("embed", o)))
    handles.append(stack.final_layer_norm.register_forward_hook(lambda m, i, o: save("norm_final", o)))

    rope_cs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    handles.append(stack.rotary_emb.register_forward_hook(lambda m, i, o: rope_cs.__setitem__("cs", o)))

    for l, layer in enumerate(stack.layers):
        handles.append(layer.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.resid_pre", args[0])))
        handles.append(layer.input_layernorm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.ln1.out", o)))

        sa = layer.attention

        def cap_qkv(m, args, out, l=l):
            # HF GPTNeoX splits [B, T, H, 3*hd] into q, k, v
            qkv = out.view(*out.shape[:-1], n_heads, 3 * hd)
            q, k, v = qkv.chunk(3, dim=-1)
            save(f"blocks.{l}.attn.q", q)
            save(f"blocks.{l}.attn.k", k)
            save(f"blocks.{l}.attn.v", v)

        handles.append(sa.query_key_value.register_forward_hook(cap_qkv))
        handles.append(sa.dense.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.attn.z", args[0])))

        def cap_attn(m, args, out, l=l):
            attn_out, attn_weights = out
            save(f"blocks.{l}.attn.out", attn_out)
            if attn_weights is not None:
                save(f"blocks.{l}.attn.pattern", attn_weights)

        handles.append(sa.register_forward_hook(cap_attn))
        handles.append(layer.post_attention_layernorm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.ln2.out", o)))
        handles.append(layer.mlp.dense_h_to_4h.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.mlp.pre", o)))
        handles.append(layer.mlp.dense_4h_to_h.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.mlp.act", args[0])))
        handles.append(layer.mlp.dense_4h_to_h.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.mlp.out", o)))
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

    cos, sin = rope_cs["cs"]
    rot_dim = cos.shape[-1]
    with torch.no_grad():
        for l in range(cfg.num_hidden_layers):
            q = torch.from_numpy(captured[f"blocks.{l}.attn.q"]).transpose(1, 2)
            k = torch.from_numpy(captured[f"blocks.{l}.attn.k"]).transpose(1, 2)
            q_r, q_p = q[..., :rot_dim], q[..., rot_dim:]
            k_r, k_p = k[..., :rot_dim], k[..., rot_dim:]
            q_r, k_r = neox_apply_rope(q_r, k_r, cos, sin)
            q_rot = torch.cat([q_r, q_p], dim=-1).transpose(1, 2).contiguous()
            k_rot = torch.cat([k_r, k_p], dim=-1).transpose(1, 2).contiguous()
            captured[f"blocks.{l}.attn.q_rot"] = q_rot.numpy()
            captured[f"blocks.{l}.attn.k_rot"] = k_rot.numpy()

    return captured


def _capture_gpt2_sites(hf_model: torch.nn.Module, input_ids: torch.Tensor) -> dict[str, np.ndarray]:
    captured: dict[str, np.ndarray] = {}
    handles: list[Any] = []
    stack = hf_model.transformer
    cfg = hf_model.config
    n_heads = cfg.n_head
    hd = cfg.n_embd // n_heads

    def save(name: str, tensor: torch.Tensor) -> None:
        captured[name] = tensor.detach().cpu().float().numpy()

    handles.append(stack.drop.register_forward_hook(lambda m, i, o: save("embed", o)))
    handles.append(stack.ln_f.register_forward_hook(lambda m, i, o: save("norm_final", o)))

    for l, layer in enumerate(stack.h):
        handles.append(layer.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.resid_pre", args[0])))
        handles.append(layer.ln_1.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.ln1.out", o)))

        sa = layer.attn

        def cap_qkv(m, args, out, l=l):
            q, k, v = out.split(cfg.n_embd, dim=-1)
            save(f"blocks.{l}.attn.q", q.view(*q.shape[:-1], n_heads, hd))
            save(f"blocks.{l}.attn.k", k.view(*k.shape[:-1], n_heads, hd))
            save(f"blocks.{l}.attn.v", v.view(*v.shape[:-1], n_heads, hd))

        handles.append(sa.c_attn.register_forward_hook(cap_qkv))
        handles.append(sa.c_proj.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.attn.z", args[0])))

        def cap_attn(m, args, out, l=l):
            attn_out, attn_weights = out
            save(f"blocks.{l}.attn.out", attn_out)
            if attn_weights is not None:
                save(f"blocks.{l}.attn.pattern", attn_weights)

        handles.append(sa.register_forward_hook(cap_attn))
        handles.append(layer.ln_2.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.resid_mid", args[0])))
        handles.append(layer.ln_2.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.ln2.out", o)))
        handles.append(layer.mlp.c_fc.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.mlp.pre", o)))
        handles.append(layer.mlp.c_proj.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.mlp.act", args[0])))
        handles.append(layer.mlp.c_proj.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.mlp.out", o)))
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

    return captured


def test_pythia_70m_real_parity_hooks_and_greedy() -> None:
    ckpt = resolve_real_checkpoint("EleutherAI/pythia-70m", wrapper_fixture="real_pythia_70m")
    if ckpt is None:
        pytest.skip("EleutherAI/pythia-70m weights not cached")

    hf_model = AutoModelForCausalLM.from_pretrained(
        ckpt, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    lp_model = melatonin.Model.load(str(ckpt))

    tokens = [510, 5347, 273, 5617, 310, 6176]
    hf_sites = _capture_pythia_sites(hf_model, torch.tensor([tokens], dtype=torch.long))
    _, lp_sites = run_melatonin_all_sites(lp_model, tokens)
    compare_site_dicts(
        hf_sites, lp_sites, max_abs_tol=1e-2, rel_tol=5e-4, min_cos_tol=0.99999, label="pythia-70m"
    )

    # Conditioning check against HF fp64: Pythia-70m L4-L5 queries reach ~970 with sharp softmax,
    # causing ~1e-4 relative f32 sensitivity; verify melatonin is no worse than HF fp32 against fp64.
    hf64 = AutoModelForCausalLM.from_pretrained(
        ckpt, dtype=torch.float64, attn_implementation="eager", local_files_only=True
    ).eval()
    with torch.no_grad():
        logits64 = hf64(input_ids=torch.tensor([tokens], dtype=torch.long), use_cache=False).logits.detach().cpu().numpy()
    err_hf32 = float(np.max(np.abs(hf_sites["logits"].astype(np.float64) - logits64)))
    err_lp = float(np.max(np.abs(lp_sites["logits"].astype(np.float64) - logits64)))
    print(f"[pythia-70m vs fp64] logits err: hf_fp32={err_hf32:.3e}, melatonin={err_lp:.3e}")
    assert err_lp <= err_hf32 * 1.1

    check_kv_or_recurrent_decode_parity(lp_model, tokens, label="pythia-70m", max_abs_tol=1e-2)
    check_greedy_parity(hf_model, lp_model, tokens, steps=32, label="pythia-70m")

    # Hook parity: residual add + neuron ablation + head ablation
    vec = np.linspace(-0.2, 0.2, 512, dtype=np.float32)
    h1 = hf_model.gpt_neox.layers[2].register_forward_pre_hook(
        lambda m, args: (args[0] + torch.from_numpy(vec).view(1, 1, -1),) + args[1:]
    )
    try:
        hf_add = run_hf_logits(hf_model, tokens)
    finally:
        h1.remove()
    hp1 = melatonin.HookProgram()
    hp1.add("blocks.2.resid_pre", vec, scale=1.0)
    lp_add = np.asarray(lp_model.forward(tokens, hooks=hp1).logits)
    assert float(np.max(np.abs(hf_add - lp_add))) < 1e-2

    # Head zero-ablation (head 3, head_dim = 64)
    h2 = hf_model.gpt_neox.layers[1].attention.dense.register_forward_pre_hook(
        lambda m, args: (args[0].index_fill(-1, torch.arange(3 * 64, 4 * 64), 0.0),) + args[1:]
    )
    try:
        hf_h = run_hf_logits(hf_model, tokens)
    finally:
        h2.remove()
    hp2 = melatonin.HookProgram()
    hp2.set_units("blocks.1.attn.z", [3], 0.0, unit_width=64)
    lp_h = np.asarray(lp_model.forward(tokens, hooks=hp2).logits)
    diff_h = float(np.max(np.abs(hf_h - lp_h)))
    print(f"[pythia-70m hook head-ablation L1 H3] max_abs={diff_h:.3e}, cos={cos_sim(hf_h, lp_h):.8f}")
    assert diff_h < 1e-2 and cos_sim(hf_h, lp_h) > 0.999999


def test_gpt2_real_parity_hooks_and_greedy() -> None:
    ckpt = resolve_real_checkpoint("openai-community/gpt2", wrapper_fixture="real_gpt2")
    if ckpt is None:
        pytest.skip("openai-community/gpt2 weights not cached")

    hf_model = AutoModelForCausalLM.from_pretrained(
        ckpt, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    lp_model = melatonin.Model.load(str(ckpt))

    tokens = [464, 3139, 286, 4881, 318, 6342]
    hf_sites = _capture_gpt2_sites(hf_model, torch.tensor([tokens], dtype=torch.long))
    _, lp_sites = run_melatonin_all_sites(lp_model, tokens)
    compare_site_dicts(hf_sites, lp_sites, max_abs_tol=2e-3, min_cos_tol=0.99999, label="gpt2")

    check_kv_or_recurrent_decode_parity(lp_model, tokens, label="gpt2", max_abs_tol=1e-3)
    check_greedy_parity(hf_model, lp_model, tokens, steps=32, label="gpt2")

    # Hook parity: MLP neuron ablation on layer 3
    units = [0, 17, 1024, 2047]
    h = hf_model.transformer.h[3].mlp.c_proj.register_forward_pre_hook(
        lambda m, args: (args[0].index_fill(-1, torch.tensor(units), 0.0),) + args[1:]
    )
    try:
        hf_ab = run_hf_logits(hf_model, tokens)
    finally:
        h.remove()
    hp = melatonin.HookProgram()
    hp.set_units("blocks.3.mlp.act", units, 0.0)
    lp_ab = np.asarray(lp_model.forward(tokens, hooks=hp).logits)
    diff = float(np.max(np.abs(hf_ab - lp_ab)))
    print(f"[gpt2 hook neuron-ablation L3] max_abs={diff:.3e}, cos={cos_sim(hf_ab, lp_ab):.8f}")
    assert diff < 2e-3
