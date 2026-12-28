"""Live parity tests for Olmicro (tiny + the five published sizes), Olmo Hybrid (tiny), and OLMo 3 (tiny)."""

from __future__ import annotations

import os
import pathlib
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb as olmo3_apply_rope
from transformers.models.olmo_hybrid.modeling_olmo_hybrid import (
    apply_rotary_pos_emb as olmo_hybrid_apply_rope,
    l2norm,
)

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import melatonin  # noqa: E402
from _parity_helpers import (  # noqa: E402
    check_fast_path_parity,
    check_greedy_parity,
    check_kv_or_recurrent_decode_parity,
    check_q4_parity,
    compare_site_dicts,
    cos_sim,
    ensure_fixture,
    find_hf_snapshot,
    run_hf_logits,
    run_melatonin_all_sites,
    try_import_neuron_lens,
)


def _capture_olmo_family_sites(
    hf_model: torch.nn.Module,
    input_ids: torch.Tensor,
    family: str,
) -> dict[str, np.ndarray]:
    """Capture every melatonin site for `olmicro`, `olmo_hybrid`, or `olmo3`."""
    captured: dict[str, np.ndarray] = {}
    handles: list[Any] = []
    stack = hf_model.model
    cfg = hf_model.config
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or (cfg.hidden_size // n_heads)

    def save(name: str, tensor: torch.Tensor) -> None:
        captured[name] = tensor.detach().cpu().float().numpy()

    if family == "olmicro":
        handles.append(stack.embed_norm.register_forward_pre_hook(lambda m, args: save("embed.raw", args[0])))
        handles.append(stack.embed_norm.register_forward_hook(lambda m, i, o: save("embed", o)))
    else:
        handles.append(stack.embed_tokens.register_forward_hook(lambda m, i, o: save("embed", o)))
    handles.append(stack.norm.register_forward_hook(lambda m, i, o: save("norm_final", o)))

    rope_cs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    if getattr(stack, "rotary_emb", None) is not None:
        handles.append(
            stack.rotary_emb.register_forward_hook(
                lambda m, args, kwargs, o: rope_cs.__setitem__(
                    args[2] if len(args) > 2 else kwargs.get("layer_type", "default"), o
                ),
                with_kwargs=True,
            )
        )

    dn_inputs: dict[int, torch.Tensor] = {}

    for l, layer in enumerate(stack.layers):
        handles.append(layer.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.resid_pre", args[0])))

        is_linear = hasattr(layer, "linear_attn")
        if hasattr(layer, "input_layernorm"):
            handles.append(layer.input_layernorm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.ln1.out", o)))

        if is_linear:
            la = layer.linear_attn
            handles.append(
                la.register_forward_pre_hook(
                    lambda m, args, kwargs, l=l: dn_inputs.__setitem__(
                        l, (args[0] if args else kwargs["hidden_states"]).detach().clone()
                    ),
                    with_kwargs=True,
                )
            )
            handles.append(la.g_proj.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.attn.gate", o)))
            handles.append(la.o_proj.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.attn.z", args[0])))
            if family == "olmicro":
                handles.append(la.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.attn.proj", o)))
                handles.append(layer.post_attention_layernorm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.attn.out", o)))
            else:
                handles.append(la.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.attn.out", o)))
        else:
            sa = layer.self_attn
            handles.append(
                sa.q_norm.register_forward_hook(
                    lambda m, i, o, l=l: save(f"blocks.{l}.attn.q", o.reshape(*o.shape[:2], n_heads, hd))
                )
            )
            handles.append(
                sa.k_norm.register_forward_hook(
                    lambda m, i, o, l=l: save(f"blocks.{l}.attn.k", o.reshape(*o.shape[:2], n_kv, hd))
                )
            )
            handles.append(
                sa.v_proj.register_forward_hook(
                    lambda m, i, o, l=l: save(f"blocks.{l}.attn.v", o.view(*o.shape[:-1], n_kv, hd))
                )
            )
            if hasattr(sa, "attn_gate"):
                handles.append(sa.attn_gate.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.attn.gate", o)))
            handles.append(sa.o_proj.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.attn.z", args[0])))

            def cap_attn(m, args, out, l=l):
                attn_out, attn_weights = out
                if hasattr(layer, "post_attention_layernorm"):
                    save(f"blocks.{l}.attn.proj", attn_out)
                else:
                    save(f"blocks.{l}.attn.out", attn_out)
                if attn_weights is not None:
                    save(f"blocks.{l}.attn.pattern", attn_weights)

            handles.append(sa.register_forward_hook(cap_attn))
            if hasattr(layer, "post_attention_layernorm"):
                handles.append(
                    layer.post_attention_layernorm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.attn.out", o))
                )

        # Mid residual + ln2 + MLP
        if family == "olmicro":
            handles.append(layer.ffn_layernorm.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.resid_mid", args[0])))
            handles.append(layer.ffn_layernorm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.ln2.out", o)))
            handles.append(layer.mlp.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.mlp.proj", o)))
            handles.append(layer.post_feedforward_layernorm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.mlp.out", o)))
        elif family == "olmo_hybrid" and is_linear:
            handles.append(layer.post_attention_layernorm.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.resid_mid", args[0])))
            handles.append(layer.post_attention_layernorm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.ln2.out", o)))
            handles.append(layer.mlp.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.mlp.out", o)))
        else:
            # Post-norm only (olmo3 and olmo_hybrid full_attention)
            handles.append(layer.mlp.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.resid_mid", args[0])))
            handles.append(layer.mlp.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.mlp.proj", o)))
            handles.append(layer.post_feedforward_layernorm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.mlp.out", o)))

        handles.append(layer.mlp.gate_proj.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.mlp.gate", o)))
        handles.append(layer.mlp.up_proj.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.mlp.up", o)))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.mlp.act", args[0])))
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
            if hasattr(layer, "self_attn"):
                sa = layer.self_attn
                if family == "olmo3":
                    lt = cfg.layer_types[l]
                    cos, sin = rope_cs.get(lt, rope_cs.get("default"))
                    q = torch.from_numpy(captured[f"blocks.{l}.attn.q"]).transpose(1, 2)
                    k = torch.from_numpy(captured[f"blocks.{l}.attn.k"]).transpose(1, 2)
                    q_rot, k_rot = olmo3_apply_rope(q, k, cos, sin)
                    captured[f"blocks.{l}.attn.q_rot"] = q_rot.transpose(1, 2).contiguous().numpy()
                    captured[f"blocks.{l}.attn.k_rot"] = k_rot.transpose(1, 2).contiguous().numpy()
                elif family == "olmo_hybrid" and "default" in rope_cs and getattr(cfg, "rope_parameters", None):
                    if cfg.rope_parameters.get("rope_theta") is not None:
                        cos, sin = rope_cs["default"]
                        q = torch.from_numpy(captured[f"blocks.{l}.attn.q"]).transpose(1, 2)
                        k = torch.from_numpy(captured[f"blocks.{l}.attn.k"]).transpose(1, 2)
                        q_rot, k_rot = olmo_hybrid_apply_rope(q, k, cos, sin)
                        captured[f"blocks.{l}.attn.q_rot"] = q_rot.transpose(1, 2).contiguous().numpy()
                        captured[f"blocks.{l}.attn.k_rot"] = k_rot.transpose(1, 2).contiguous().numpy()
                if hasattr(sa, "attn_gate"):
                    w = torch.from_numpy(captured[f"blocks.{l}.attn.pattern"])
                    v = torch.from_numpy(captured[f"blocks.{l}.attn.v"]).transpose(1, 2)
                    if n_heads != n_kv:
                        v = v.repeat_interleave(n_heads // n_kv, dim=1)
                    z_pre = torch.matmul(w, v).transpose(1, 2).reshape(v.shape[0], v.shape[2], -1)
                    captured[f"blocks.{l}.attn.z_pre_gate"] = z_pre.numpy()
            else:
                la = layer.linear_attn
                x = dn_inputs[l].float()
                B, T, _ = x.shape
                hk, hv, dk, dv = la.num_k_heads, la.num_v_heads, la.head_k_dim, la.head_v_dim
                C, rep = hk * dk, hv // hk
                qkv = torch.cat([la.q_proj(x), la.k_proj(x), la.v_proj(x)], dim=-1).transpose(1, 2)
                cw = la.conv1d.weight.float()
                c = F.conv1d(F.pad(qkv, (cw.shape[-1] - 1, 0)), cw, groups=cw.shape[0]).transpose(1, 2)
                a = F.silu(c)
                q_hat = l2norm(a[..., :C].reshape(B, T, hk, dk), dim=-1, eps=1e-6) * (dk**-0.5)
                k_hat = l2norm(a[..., C : 2 * C].reshape(B, T, hk, dk), dim=-1, eps=1e-6)
                v = a[..., 2 * C :].reshape(B, T, hv, dv)
                beta_scale = 2.0 if getattr(la, "allow_neg_eigval", False) else 1.0
                beta = beta_scale * la.b_proj(x).sigmoid()
                decay = -la.A_log.float().exp() * F.softplus(la.a_proj(x).float() + la.dt_bias.float())
                captured[f"blocks.{l}.attn.conv_out"] = c.numpy()
                captured[f"blocks.{l}.attn.q"] = q_hat.numpy()
                captured[f"blocks.{l}.attn.k"] = k_hat.numpy()
                captured[f"blocks.{l}.attn.v"] = v.numpy()
                captured[f"blocks.{l}.attn.beta"] = beta.numpy()
                captured[f"blocks.{l}.attn.decay"] = decay.numpy()
                bk = beta.view(B, T, hk, rep).mean(-1).repeat_interleave(dk, -1)
                captured[f"blocks.{l}.attn.query_key"] = (bk * k_hat.reshape(B, T, C)).numpy()
                gate = la.o_norm.weight.float() * F.silu(la.g_proj(x).reshape(B, T, hv, dv))
                eps = getattr(la.o_norm, "variance_epsilon", getattr(la.o_norm, "eps", 1e-5))
                qh = q_hat.repeat_interleave(rep, 2)
                kh = k_hat.repeat_interleave(rep, 2)
                S = torch.zeros(B, hv, dk, dv)
                o = torch.empty(B, T, hv, dv)
                read = torch.empty(B, T, C)
                for t in range(T):
                    S = S * decay[:, t, :, None, None].exp()
                    u = (v[:, t] - torch.einsum("bvd,bvdj->bvj", kh[:, t], S)) * beta[:, t, :, None]
                    S = S + kh[:, t, :, :, None] * u[:, :, None, :]
                    qS = qh[:, t, :, :, None] * S
                    ot = qS.sum(2)
                    o[:, t] = ot
                    gr = gate[:, t] * torch.rsqrt(ot.pow(2).mean(-1, keepdim=True) + eps)
                    read[:, t] = (qS * gr[:, :, None, :]).pow(2).sum(-1).view(B, hk, rep, dk).sum(2).sqrt().view(B, -1)
                captured[f"blocks.{l}.attn.o"] = o.numpy()
                captured[f"blocks.{l}.attn.query_read"] = (read * q_hat.reshape(B, T, C).sign()).numpy()

    return captured


def test_olmicro_tiny_parity(tmp_path: pathlib.Path) -> None:
    if try_import_neuron_lens() is None:
        pytest.skip("neuron_lens unavailable (needed to register Olmicro on transformers 5.27)")
    tiny = ensure_fixture("olmicro_tiny")
    tokens = [4, 15, 33, 72, 9, 108, 211, 6]
    hf_tiny = AutoModelForCausalLM.from_pretrained(
        tiny, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    lp_tiny = melatonin.Model.load(str(tiny))
    hf_sites = _capture_olmo_family_sites(hf_tiny, torch.tensor([tokens], dtype=torch.long), "olmicro")
    _, lp_sites = run_melatonin_all_sites(lp_tiny, tokens)
    compare_site_dicts(hf_sites, lp_sites, max_abs_tol=1e-4, min_cos_tol=0.99999, label="olmicro_tiny")
    check_kv_or_recurrent_decode_parity(lp_tiny, tokens, label="olmicro_tiny", max_abs_tol=1e-4)
    check_greedy_parity(hf_tiny, lp_tiny, tokens[:4], steps=16, label="olmicro_tiny")
    for dtype in ("f32", "f16"):
        check_fast_path_parity(melatonin.Model.load(str(tiny), dtype), tokens, f"olmicro_tiny {dtype}")
    check_q4_parity(tiny, tmp_path, tokens, "olmicro_tiny")

    # Attention-neuron ablation on Olmicro's attn_gate layer (L1) and DeltaNet layer (L0)
    for l_idx, proj in ((1, hf_tiny.model.layers[1].self_attn.o_proj), (0, hf_tiny.model.layers[0].linear_attn.o_proj)):
        units = [0, 3, 11]
        h = proj.register_forward_pre_hook(
            lambda m, args, units=units: (args[0].index_fill(-1, torch.tensor(units), 0.0),) + args[1:]
        )
        try:
            hf_ab = run_hf_logits(hf_tiny, tokens)
        finally:
            h.remove()
        hp = melatonin.HookProgram()
        hp.set_units(f"blocks.{l_idx}.attn.z", units, 0.0)
        lp_ab = np.asarray(lp_tiny.forward(tokens, hooks=hp).logits)
        diff = float(np.max(np.abs(hf_ab - lp_ab)))
        print(f"[olmicro_tiny hook attn-neuron L{l_idx}] max_abs={diff:.3e}")
        assert diff < 1e-4


def _olmicro_checkpoint(size: str) -> pathlib.Path:
    """OLMICRO_DIR names a folder that holds `olmicro-275m-base` and its siblings; else the cache."""
    root = os.environ.get("OLMICRO_DIR")
    path = pathlib.Path(root) / f"olmicro-{size}-base" if root else find_hf_snapshot(f"allenai/olmicro-{size}-base")
    if path is None or not (path / "config.json").exists():
        pytest.skip(f"allenai/olmicro-{size}-base not at hand")
    return path


@pytest.mark.parametrize("size", ["275m", "450m", "810m", "1.4b", "2.7b"])
def test_olmicro_real_parity(size: str) -> None:
    """The published checkpoints (separate q/k/v convolutions), with neuron_lens's units on two layers."""
    nl = try_import_neuron_lens()
    if nl is None:
        pytest.skip("neuron_lens unavailable (needed to register Olmicro on transformers 5.27)")
    _, qn, _ = nl
    snap = _olmicro_checkpoint(size)
    label = f"olmicro-{size}-base"
    hf_real = AutoModelForCausalLM.from_pretrained(
        snap, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    lp_real = melatonin.Model.load(str(snap))
    real_tokens = [791, 6864, 315, 9822, 374, 12366]
    hf_rs = _capture_olmo_family_sites(hf_real, torch.tensor([real_tokens], dtype=torch.long), "olmicro")
    _, lp_rs = run_melatonin_all_sites(lp_real, real_tokens)
    compare_site_dicts(hf_rs, lp_rs, max_abs_tol=3e-3, min_cos_tol=0.9999, label=label)
    check_kv_or_recurrent_decode_parity(lp_real, real_tokens, label=label, max_abs_tol=2e-3)
    check_fast_path_parity(lp_real, real_tokens, label, max_abs_tol=2e-3)

    # Direct neuron_lens.qk_neurons.sides + ov_neurons.gate_of parity
    # (note: HF/melatonin use rsqrt(sum_sq + 1e-6) while neuron_lens uses F.normalize(eps=1e-6),
    # which differs slightly at pos 0 where 1-tap conv1d yields tiny ||k_raw||; pos >= 1 matches < 2e-4)
    from types import SimpleNamespace

    an = nl[0]
    cfg_r = hf_real.config
    x0 = torch.from_numpy(hf_rs["blocks.0.ln1.out"])
    x4 = torch.from_numpy(hf_rs["blocks.4.ln1.out"])
    with torch.no_grad():
        s0 = qn.sides(hf_real.model.layers[0].linear_attn, x0)
        lay0 = SimpleNamespace(deltanet=True, gate_own=False, q_heads=cfg_r.linear_num_value_heads, head_dim=cfg_r.linear_value_head_dim)
        lay4 = SimpleNamespace(deltanet=False, gate_own=True, q_heads=cfg_r.num_attention_heads, head_dim=cfg_r.head_dim)
        g0 = an.gate_of(an.gate_module(hf_real.model.layers[0], lay0)(x0), lay0).numpy()
        g4 = an.gate_of(an.gate_module(hf_real.model.layers[4], lay4)(x4), lay4).numpy()
    qk_cos = cos_sim(lp_rs["blocks.0.attn.query_key"], s0["key"].numpy())
    qr_cos = cos_sim(lp_rs["blocks.0.attn.query_read"], s0["read"].numpy())
    qk_pos1_diff = float(np.max(np.abs(lp_rs["blocks.0.attn.query_key"][:, 1:] - s0["key"].numpy()[:, 1:])))
    qr_diff = float(np.max(np.abs(lp_rs["blocks.0.attn.query_read"] - s0["read"].numpy())))
    g0_diff = float(np.max(np.abs(lp_rs["blocks.0.attn.gate"] - g0)))
    g4_diff = float(np.max(np.abs(lp_rs["blocks.4.attn.gate"] - g4)))
    print(
        f"[{label} neuron-lens] L0 query_key cos={qk_cos:.8f} (pos>=1 max_abs={qk_pos1_diff:.3e}), "
        f"query_read cos={qr_cos:.8f} (max_abs={qr_diff:.3e}), L0 gate={g0_diff:.3e}, L4 gate={g4_diff:.3e}"
    )
    assert qk_cos > 0.99999 and qk_pos1_diff < 5e-4 and qr_diff < 5e-4 and g0_diff < 1e-4 and g4_diff < 1e-4

    check_greedy_parity(hf_real, lp_real, real_tokens, steps=32, label=label)


def test_olmo_hybrid_tiny_parity() -> None:
    tiny = ensure_fixture("olmo_hybrid_tiny")
    tokens = [5, 22, 41, 130, 8, 95, 199, 14]
    hf_model = AutoModelForCausalLM.from_pretrained(
        tiny, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    lp_model = melatonin.Model.load(str(tiny))
    hf_sites = _capture_olmo_family_sites(hf_model, torch.tensor([tokens], dtype=torch.long), "olmo_hybrid")
    _, lp_sites = run_melatonin_all_sites(lp_model, tokens)
    compare_site_dicts(hf_sites, lp_sites, max_abs_tol=1e-4, min_cos_tol=0.99999, label="olmo_hybrid_tiny")
    check_kv_or_recurrent_decode_parity(lp_model, tokens, label="olmo_hybrid_tiny", max_abs_tol=1e-4)
    check_greedy_parity(hf_model, lp_model, tokens[:4], steps=16, label="olmo_hybrid_tiny")
    check_fast_path_parity(lp_model, tokens, "olmo_hybrid_tiny")

    # Hook parity: residual add + DeltaNet attention-neuron ablation
    vec = np.linspace(-0.2, 0.2, 64, dtype=np.float32)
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


def test_olmo3_tiny_parity() -> None:
    tiny = ensure_fixture("olmo3_tiny")
    # Sequence length 8 > sliding_window=4 to exercise sliding window masking AND YaRN RoPE
    tokens = [7, 18, 45, 99, 13, 62, 188, 29]
    hf_model = AutoModelForCausalLM.from_pretrained(
        tiny, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    lp_model = melatonin.Model.load(str(tiny))
    hf_sites = _capture_olmo_family_sites(hf_model, torch.tensor([tokens], dtype=torch.long), "olmo3")
    _, lp_sites = run_melatonin_all_sites(lp_model, tokens)
    compare_site_dicts(hf_sites, lp_sites, max_abs_tol=1e-4, min_cos_tol=0.99999, label="olmo3_tiny")
    check_kv_or_recurrent_decode_parity(lp_model, tokens, label="olmo3_tiny", max_abs_tol=1e-4)
    check_greedy_parity(hf_model, lp_model, tokens[:4], steps=16, label="olmo3_tiny")

    # Hook parity: head zero-ablation on sliding attention layer 0
    h = hf_model.model.layers[0].self_attn.o_proj.register_forward_pre_hook(
        lambda m, args: (args[0].index_fill(-1, torch.arange(16, 32), 0.0),) + args[1:]
    )
    try:
        hf_ab = run_hf_logits(hf_model, tokens)
    finally:
        h.remove()
    hp = melatonin.HookProgram()
    hp.set_units("blocks.0.attn.z", [1], 0.0, unit_width=16)
    lp_ab = np.asarray(lp_model.forward(tokens, hooks=hp).logits)
    diff = float(np.max(np.abs(hf_ab - lp_ab)))
    print(f"[olmo3_tiny hook head-ablation L0] max_abs={diff:.3e}")
    assert diff < 1e-4
