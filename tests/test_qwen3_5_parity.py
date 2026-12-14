"""Live parity tests for Qwen3.5 (tiny random + real Qwen/Qwen3.5-0.8B) against HF and neuron-lens."""

from __future__ import annotations

import os
import pathlib
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, l2norm

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import melatonin  # noqa: E402
from _parity_helpers import (  # noqa: E402
    check_greedy_parity,
    check_kv_or_recurrent_decode_parity,
    compare_site_dicts,
    cos_sim,
    ensure_fixture,
    find_hf_snapshot,
    run_hf_logits,
    run_melatonin_all_sites,
    try_import_neuron_lens,
)


def _get_text_stack(hf_model: torch.nn.Module):
    if hasattr(hf_model.model, "language_model"):
        return hf_model.model.language_model
    return hf_model.model


def _get_text_config(hf_model: torch.nn.Module):
    return getattr(hf_model.config, "text_config", hf_model.config)


def capture_hf_qwen3_5_sites(
    hf_model: torch.nn.Module,
    input_ids: torch.Tensor,
) -> dict[str, np.ndarray]:
    captured: dict[str, np.ndarray] = {}
    handles: list[Any] = []
    stack = _get_text_stack(hf_model)
    cfg = _get_text_config(hf_model)
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", cfg.hidden_size // n_heads)

    def save(name: str, tensor: torch.Tensor) -> None:
        captured[name] = tensor.detach().cpu().float().numpy()

    handles.append(stack.embed_tokens.register_forward_hook(lambda m, i, o: save("embed", o)))
    handles.append(stack.norm.register_forward_hook(lambda m, i, o: save("norm_final", o)))

    rope_cs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    handles.append(stack.rotary_emb.register_forward_hook(lambda m, i, o: rope_cs.__setitem__("cs", o)))

    dn_inputs: dict[int, torch.Tensor] = {}

    for l, layer in enumerate(stack.layers):
        handles.append(layer.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.resid_pre", args[0])))
        handles.append(layer.input_layernorm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.ln1.out", o)))

        if hasattr(layer, "self_attn"):
            sa = layer.self_attn
            handles.append(
                sa.q_proj.register_forward_hook(
                    lambda m, i, o, l=l: save(
                        f"blocks.{l}.attn.gate",
                        torch.chunk(o.view(*o.shape[:-1], n_heads, hd * 2), 2, dim=-1)[1].reshape(*o.shape[:-1], -1),
                    )
                )
            )
            handles.append(sa.q_norm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.attn.q", o)))
            handles.append(sa.k_norm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.attn.k", o)))
            handles.append(
                sa.v_proj.register_forward_hook(
                    lambda m, i, o, l=l: save(f"blocks.{l}.attn.v", o.view(*o.shape[:-1], n_kv, hd))
                )
            )
            handles.append(sa.o_proj.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.attn.z", args[0])))

            def cap_attn(m, args, out, l=l):
                attn_out, attn_weights = out
                save(f"blocks.{l}.attn.out", attn_out)
                if attn_weights is not None:
                    save(f"blocks.{l}.attn.pattern", attn_weights)

            handles.append(sa.register_forward_hook(cap_attn))
        else:
            la = layer.linear_attn
            handles.append(
                la.register_forward_pre_hook(
                    lambda m, args, kwargs, l=l: dn_inputs.__setitem__(
                        l, (args[0] if args else kwargs["hidden_states"]).detach().clone()
                    ),
                    with_kwargs=True,
                )
            )
            handles.append(la.in_proj_z.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.attn.gate", o)))
            handles.append(la.out_proj.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.attn.z", args[0])))
            handles.append(la.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.attn.out", o)))

        handles.append(layer.post_attention_layernorm.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.resid_mid", args[0])))
        handles.append(layer.post_attention_layernorm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.ln2.out", o)))
        handles.append(layer.mlp.gate_proj.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.mlp.gate", o)))
        handles.append(layer.mlp.up_proj.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.mlp.up", o)))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.mlp.act", args[0])))
        handles.append(layer.mlp.down_proj.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.mlp.out", o)))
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
    with torch.no_grad():
        for l, layer in enumerate(stack.layers):
            if hasattr(layer, "self_attn"):
                q = torch.from_numpy(captured[f"blocks.{l}.attn.q"]).transpose(1, 2)
                k = torch.from_numpy(captured[f"blocks.{l}.attn.k"]).transpose(1, 2)
                q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
                captured[f"blocks.{l}.attn.q_rot"] = q_rot.transpose(1, 2).contiguous().numpy()
                captured[f"blocks.{l}.attn.k_rot"] = k_rot.transpose(1, 2).contiguous().numpy()
                # z_pre_gate = attn_weights @ repeat_kv(v)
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
                C = hk * dk
                mixed = la.in_proj_qkv(x).transpose(1, 2)
                cw = la.conv1d.weight.float()
                c = F.conv1d(F.pad(mixed, (cw.shape[-1] - 1, 0)), cw, groups=cw.shape[0]).transpose(1, 2)
                a = F.silu(c)
                q_hat = l2norm(a[..., :C].reshape(B, T, hk, dk), dim=-1, eps=1e-6) * (dk**-0.5)
                k_hat = l2norm(a[..., C : 2 * C].reshape(B, T, hk, dk), dim=-1, eps=1e-6)
                v = a[..., 2 * C :].reshape(B, T, hv, dv)
                beta = la.in_proj_b(x).sigmoid()
                decay = -la.A_log.float().exp() * F.softplus(la.in_proj_a(x).float() + la.dt_bias.float())
                captured[f"blocks.{l}.attn.conv_out"] = c.numpy()
                captured[f"blocks.{l}.attn.q"] = q_hat.numpy()
                captured[f"blocks.{l}.attn.k"] = k_hat.numpy()
                captured[f"blocks.{l}.attn.v"] = v.numpy()
                captured[f"blocks.{l}.attn.beta"] = beta.numpy()
                captured[f"blocks.{l}.attn.decay"] = decay.numpy()
                rep = hv // hk
                bk = beta.view(B, T, hk, rep).mean(-1).repeat_interleave(dk, -1)
                captured[f"blocks.{l}.attn.query_key"] = (bk * k_hat.reshape(B, T, C)).numpy()
                gate = la.norm.weight.float() * F.silu(la.in_proj_z(x).reshape(B, T, hv, dv))
                eps = getattr(la.norm, "eps", 1e-6)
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


def test_qwen3_5_tiny_sites_decode_units_and_hooks() -> None:
    tiny = ensure_fixture("qwen3_5_tiny")
    tokens = [3, 19, 44, 128, 7, 91, 200, 12]

    hf_model = AutoModelForCausalLM.from_pretrained(
        tiny, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    lp_model = melatonin.Model.load(str(tiny))

    # 1. All-site parity (includes neuron-lens query_neurons.sides when importable)
    hf_sites = capture_hf_qwen3_5_sites(hf_model, torch.tensor([tokens], dtype=torch.long))
    _, lp_sites = run_melatonin_all_sites(lp_model, tokens)
    compare_site_dicts(hf_sites, lp_sites, max_abs_tol=1e-4, min_cos_tol=0.99999, label="qwen3_5_tiny")

    # 2. Recurrent + KV decode parity (full prefill == step-by-step == mixed prefill+decode)
    check_kv_or_recurrent_decode_parity(lp_model, tokens, label="qwen3_5_tiny", max_abs_tol=1e-4)

    # 3. Greedy decode parity
    check_greedy_parity(hf_model, lp_model, tokens[:4], steps=16, label="qwen3_5_tiny")

    # 4. Direct neuron-lens unit parity (attention neurons + query neurons)
    nl = try_import_neuron_lens()
    if nl is not None:
        _, qn, _ = nl
        x0 = torch.from_numpy(hf_sites["blocks.0.ln1.out"])
        with torch.no_grad():
            s0 = qn.sides(hf_model.model.layers[0].linear_attn, x0)
        # Note: neuron_lens uses F.normalize(eps=1e-6) vs HF/melatonin's rsqrt(sum_sq + 1e-6);
        # on tiny random init with ||x||~1e-3 this shifts scale slightly, while cos stays > 0.9999.
        qk_cos = cos_sim(lp_sites["blocks.0.attn.query_key"], s0["key"].numpy())
        qr_cos = cos_sim(lp_sites["blocks.0.attn.query_read"], s0["read"].numpy())
        print(f"[qwen3_5_tiny neuron-lens] query_key cos={qk_cos:.8f}, query_read cos={qr_cos:.8f}")
        assert qk_cos > 0.9999 and qr_cos > 0.9999

    # 5. Hook parity: attention-neuron ablation on gated full-attn (layer 2) AND DeltaNet (layer 0)
    for layer_idx, site_mod in ((2, hf_model.model.layers[2].self_attn.o_proj), (0, hf_model.model.layers[0].linear_attn.out_proj)):
        units = [1, 5, 19, 31]
        h = site_mod.register_forward_pre_hook(
            lambda m, args, units=units: (args[0].index_fill(-1, torch.tensor(units), 0.0),) + args[1:]
        )
        try:
            hf_out = run_hf_logits(hf_model, tokens)
        finally:
            h.remove()
        hp = melatonin.HookProgram()
        hp.set_units(f"blocks.{layer_idx}.attn.z", units, 0.0)
        lp_out = np.asarray(lp_model.forward(tokens, hooks=hp).logits)
        diff = float(np.max(np.abs(hf_out - lp_out)))
        print(f"[qwen3_5_tiny hook attn-neuron L{layer_idx}] max_abs={diff:.3e}, cos={cos_sim(hf_out, lp_out):.8f}")
        assert diff < 1e-4

    # 6. Hook parity: DeltaNet query-neuron key-side ablation (blocks.0.attn.query_key -> k_hat zeroing)
    #    AND query-side ablation (blocks.0.attn.q -> q_hat zeroing), verified against exact manual PyTorch DeltaNet
    q_units = [0, 3, 17]
    la0 = hf_model.model.layers[0].linear_attn

    def _run_manual_deltanet_with_ablation(x: torch.Tensor, ablate_key: list[int] | None, ablate_q: list[int] | None):
        B, T, _ = x.shape
        hk, hv, dk, dv = la0.num_k_heads, la0.num_v_heads, la0.head_k_dim, la0.head_v_dim
        C, rep = hk * dk, hv // hk
        mixed = la0.in_proj_qkv(x).transpose(1, 2)
        cw = la0.conv1d.weight
        c = F.conv1d(F.pad(mixed, (cw.shape[-1] - 1, 0)), cw, groups=cw.shape[0]).transpose(1, 2)
        a = F.silu(c)
        q_hat = (l2norm(a[..., :C].reshape(B, T, hk, dk), dim=-1, eps=1e-6) * (dk**-0.5)).reshape(B, T, C)
        k_hat = l2norm(a[..., C : 2 * C].reshape(B, T, hk, dk), dim=-1, eps=1e-6).reshape(B, T, C)
        if ablate_key:
            k_hat = k_hat.clone()
            k_hat[..., ablate_key] = 0.0
        if ablate_q:
            q_hat = q_hat.clone()
            q_hat[..., ablate_q] = 0.0
        qh = q_hat.reshape(B, T, hk, dk).repeat_interleave(rep, 2)
        kh = k_hat.reshape(B, T, hk, dk).repeat_interleave(rep, 2)
        v = a[..., 2 * C :].reshape(B, T, hv, dv)
        beta = la0.in_proj_b(x).sigmoid()
        decay = -la0.A_log.float().exp() * F.softplus(la0.in_proj_a(x).float() + la0.dt_bias.float())
        S = torch.zeros(B, hv, dk, dv)
        o = torch.empty(B, T, hv, dv)
        for t in range(T):
            S = S * decay[:, t, :, None, None].exp()
            u = (v[:, t] - torch.einsum("bvd,bvdj->bvj", kh[:, t], S)) * beta[:, t, :, None]
            S = S + kh[:, t, :, :, None] * u[:, :, None, :]
            o[:, t] = torch.einsum("bvd,bvdj->bvj", qh[:, t], S)
        z = la0.in_proj_z(x).reshape(-1, dv)
        core = la0.norm(o.reshape(-1, dv), z).reshape(B, T, -1)
        return la0.out_proj(core)

    # 6a. Key-side ablation via blocks.0.attn.query_key
    h_key = la0.register_forward_hook(
        lambda m, args, kwargs, out: _run_manual_deltanet_with_ablation(
            args[0] if args else kwargs["hidden_states"], q_units, None
        ),
        with_kwargs=True,
    )
    try:
        hf_key_ab = run_hf_logits(hf_model, tokens)
    finally:
        h_key.remove()
    hp_key = melatonin.HookProgram()
    hp_key.set_units("blocks.0.attn.query_key", q_units, 0.0)
    lp_key_ab = np.asarray(lp_model.forward(tokens, hooks=hp_key).logits)
    diff_k = float(np.max(np.abs(hf_key_ab - lp_key_ab)))
    print(f"[qwen3_5_tiny hook query-neuron key-side] max_abs={diff_k:.3e}, cos={cos_sim(hf_key_ab, lp_key_ab):.8f}")
    assert diff_k < 1e-4
    assert float(np.max(np.abs(hf_key_ab - hf_sites["logits"]))) > 1e-4

    # 6b. Query-side ablation via blocks.0.attn.q (also verify query_read zeroes on ablated channels)
    h_q = la0.register_forward_hook(
        lambda m, args, kwargs, out: _run_manual_deltanet_with_ablation(
            args[0] if args else kwargs["hidden_states"], None, q_units
        ),
        with_kwargs=True,
    )
    try:
        hf_q_ab = run_hf_logits(hf_model, tokens)
    finally:
        h_q.remove()
    hp_q = melatonin.HookProgram()
    hp_q.set_units("blocks.0.attn.q", q_units, 0.0)
    hp_q.read("blocks.0.attn.query_read")
    out_q = lp_model.forward(tokens, hooks=hp_q)
    lp_q_ab = np.asarray(out_q.logits)
    qr_after = np.asarray(out_q.reads["blocks.0.attn.query_read"])
    diff_q = float(np.max(np.abs(hf_q_ab - lp_q_ab)))
    print(f"[qwen3_5_tiny hook query-neuron query-side] max_abs={diff_q:.3e}, cos={cos_sim(hf_q_ab, lp_q_ab):.8f}")
    assert diff_q < 1e-4
    assert float(np.max(np.abs(qr_after[:, :, q_units]))) == 0.0

    # 7. PositionSpec::FromAbsolute(1) skips position 0 (drowse sink-skipping semantics)
    hp_abs = melatonin.HookProgram()
    hp_abs.set_units("blocks.2.attn.z", [0, 1], 0.0, positions=("from_abs", 1))
    hp_abs.read("blocks.2.attn.z")
    out_abs = lp_model.forward(tokens, hooks=hp_abs)
    z_abs = np.asarray(out_abs.reads["blocks.2.attn.z"])
    assert np.allclose(z_abs[:, 0, :2], lp_sites["blocks.2.attn.z"][:, 0, :2], atol=1e-6)
    assert float(np.max(np.abs(z_abs[:, 1:, :2]))) == 0.0


def test_qwen3_5_08b_real_parity_and_greedy() -> None:
    snap = find_hf_snapshot("Qwen/Qwen3.5-0.8B")
    if snap is None or not (snap / "config.json").exists():
        pytest.skip("Qwen/Qwen3.5-0.8B not cached")

    hf_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        snap, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    lp_model = melatonin.Model.load(str(snap))

    tokens = [785, 6722, 315, 9625, 374]
    hf_sites = capture_hf_qwen3_5_sites(hf_model, torch.tensor([tokens], dtype=torch.long))
    _, lp_sites = run_melatonin_all_sites(lp_model, tokens)
    compare_site_dicts(hf_sites, lp_sites, max_abs_tol=3e-3, min_cos_tol=0.9999, label="Qwen3.5-0.8B")

    # Recurrent + KV decode parity on real 24-layer Qwen3.5-0.8B
    check_kv_or_recurrent_decode_parity(lp_model, tokens, label="Qwen3.5-0.8B", max_abs_tol=2e-3)

    # Direct neuron-lens unit parity on real Qwen3.5-0.8B (query_neurons + attn_neurons)
    nl = try_import_neuron_lens()
    if nl is not None:
        from types import SimpleNamespace

        an, qn, _ = nl
        stack = _get_text_stack(hf_model)
        cfg = _get_text_config(hf_model)
        x0 = torch.from_numpy(hf_sites["blocks.0.ln1.out"])
        x3 = torch.from_numpy(hf_sites["blocks.3.ln1.out"])
        with torch.no_grad():
            s0 = qn.sides(stack.layers[0].linear_attn, x0)
            # Attention-neuron gate pre-activation via neuron_lens.attn_neurons.gate_module / gate_of
            lay0 = SimpleNamespace(deltanet=True, gate_own=False, q_heads=cfg.linear_num_value_heads, head_dim=cfg.linear_value_head_dim)
            lay3 = SimpleNamespace(deltanet=False, gate_own=False, q_heads=cfg.num_attention_heads, head_dim=cfg.head_dim)
            g0 = an.gate_of(an.gate_module(stack.layers[0], lay0)(x0), lay0).numpy()
            g3 = an.gate_of(an.gate_module(stack.layers[3], lay3)(x3), lay3).numpy()
        qk_diff = float(np.max(np.abs(lp_sites["blocks.0.attn.query_key"] - s0["key"].numpy())))
        qr_diff = float(np.max(np.abs(lp_sites["blocks.0.attn.query_read"] - s0["read"].numpy())))
        g0_diff = float(np.max(np.abs(lp_sites["blocks.0.attn.gate"] - g0)))
        g3_diff = float(np.max(np.abs(lp_sites["blocks.3.attn.gate"] - g3)))
        print(
            f"[Qwen3.5-0.8B neuron-lens] L0 query_key={qk_diff:.3e}, query_read={qr_diff:.3e}, "
            f"L0 attn_gate={g0_diff:.3e}, L3 attn_gate={g3_diff:.3e}"
        )
        assert qk_diff < 5e-4 and qr_diff < 5e-4 and g0_diff < 1e-4 and g3_diff < 1e-4

    # 32-step greedy decode parity
    check_greedy_parity(hf_model, lp_model, tokens, steps=32, label="Qwen3.5-0.8B")
