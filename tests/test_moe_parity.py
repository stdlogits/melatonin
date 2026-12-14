"""Live parity tests for Qwen3-MoE and Qwen3.5-MoE against HF and neuron-lens.experts."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    apply_rotary_pos_emb as q35_apply_rope,
    l2norm,
)
from transformers.models.qwen3_moe.modeling_qwen3_moe import apply_rotary_pos_emb as q3_apply_rope

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import melatonin  # noqa: E402
from _parity_helpers import (  # noqa: E402
    check_greedy_parity,
    check_kv_or_recurrent_decode_parity,
    compare_site_dicts,
    cos_sim,
    ensure_fixture,
    run_hf_logits,
    run_melatonin_all_sites,
    try_import_neuron_lens,
)


def _capture_moe_sites(
    hf_model: torch.nn.Module,
    input_ids: torch.Tensor,
    is_qwen3_5: bool,
) -> tuple[dict[str, np.ndarray], dict[int, Any]]:
    captured: dict[str, np.ndarray] = {}
    tapped: dict[int, Any] = {}
    handles: list[Any] = []
    stack = hf_model.model
    cfg = hf_model.config
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", cfg.hidden_size // n_heads)
    B, T = input_ids.shape

    def save(name: str, tensor: torch.Tensor) -> None:
        captured[name] = tensor.detach().cpu().float().numpy()

    handles.append(stack.embed_tokens.register_forward_hook(lambda m, i, o: save("embed", o)))
    handles.append(stack.norm.register_forward_hook(lambda m, i, o: save("norm_final", o)))

    rope_cs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    handles.append(stack.rotary_emb.register_forward_hook(lambda m, i, o: rope_cs.__setitem__("cs", o)))

    dn_inputs: dict[int, torch.Tensor] = {}
    moe_caps: dict[int, dict[str, torch.Tensor]] = {}

    nl = try_import_neuron_lens()
    experts_mod = nl[2] if nl is not None else None
    taps = []

    for l, layer in enumerate(stack.layers):
        handles.append(layer.register_forward_pre_hook(lambda m, args, l=l: save(f"blocks.{l}.resid_pre", args[0])))
        handles.append(layer.input_layernorm.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.ln1.out", o)))

        if hasattr(layer, "self_attn"):
            sa = layer.self_attn
            if is_qwen3_5:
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

        mlp = layer.mlp
        moe_caps[l] = {}
        handles.append(
            mlp.register_forward_pre_hook(
                lambda m, args, l=l: moe_caps[l].__setitem__("x", args[0].detach().clone())
            )
        )

        def cap_gate(m, args, out, l=l):
            logits, weights, indices = out
            moe_caps[l]["logits"] = logits.detach().clone()
            moe_caps[l]["weights"] = weights.detach().clone()
            moe_caps[l]["indices"] = indices.detach().clone()
            captured[f"blocks.{l}.mlp.router_logits"] = logits.detach().cpu().float().view(B, T, -1).numpy()
            captured[f"blocks.{l}.mlp.router_weights"] = weights.detach().cpu().float().view(B, T, -1).numpy()
            captured[f"blocks.{l}.mlp.router_indices"] = indices.detach().cpu().numpy().astype(np.uint32).reshape(B, T, -1)

        handles.append(mlp.gate.register_forward_hook(cap_gate))
        handles.append(mlp.register_forward_hook(lambda m, i, o, l=l: save(f"blocks.{l}.mlp.out", o)))
        if experts_mod is not None:
            taps.append(experts_mod.Tap(mlp, lambda r, l=l: tapped.__setitem__(l, r)))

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
        for t in taps:
            t.remove()

    cos, sin = rope_cs["cs"]
    with torch.no_grad():
        for l, layer in enumerate(stack.layers):
            if hasattr(layer, "self_attn"):
                q = torch.from_numpy(captured[f"blocks.{l}.attn.q"]).transpose(1, 2)
                k = torch.from_numpy(captured[f"blocks.{l}.attn.k"]).transpose(1, 2)
                apply_fn = q35_apply_rope if is_qwen3_5 else q3_apply_rope
                q_rot, k_rot = apply_fn(q, k, cos, sin)
                captured[f"blocks.{l}.attn.q_rot"] = q_rot.transpose(1, 2).contiguous().numpy()
                captured[f"blocks.{l}.attn.k_rot"] = k_rot.transpose(1, 2).contiguous().numpy()
                if is_qwen3_5:
                    w = torch.from_numpy(captured[f"blocks.{l}.attn.pattern"])
                    v = torch.from_numpy(captured[f"blocks.{l}.attn.v"]).transpose(1, 2)
                    if n_heads != n_kv:
                        v = v.repeat_interleave(n_heads // n_kv, dim=1)
                    z_pre = torch.matmul(w, v).transpose(1, 2).reshape(v.shape[0], v.shape[2], -1)
                    captured[f"blocks.{l}.attn.z_pre_gate"] = z_pre.numpy()
            else:
                la = layer.linear_attn
                x = dn_inputs[l].float()
                hk, hv, dk, dv = la.num_k_heads, la.num_v_heads, la.head_k_dim, la.head_v_dim
                C, rep = hk * dk, hv // hk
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

            # MoE unit sites: mlp.act, mlp.shared.act, mlp.expert_out, mlp.expert_norm
            mlp = layer.mlp
            ex = mlp.experts
            E, I = ex.num_experts, ex.intermediate_dim
            x_flat = moe_caps[l]["x"].reshape(B * T, -1).float()
            idx = moe_caps[l]["indices"].reshape(B * T, -1)
            w = moe_caps[l]["weights"].reshape(B * T, -1).float()
            top_k = idx.shape[1]

            has_shared = hasattr(mlp, "shared_expert") and mlp.shared_expert is not None
            sh_dim = mlp.shared_expert.down_proj.in_features if has_shared else 0
            dense_act = torch.zeros(B * T, E * I + sh_dim, dtype=torch.float32)
            expert_out = torch.zeros(B * T, top_k, x_flat.shape[-1], dtype=torch.float32)
            expert_norm = torch.zeros(B * T, E, dtype=torch.float32)

            for r_i in range(B * T):
                for s_i in range(top_k):
                    e_id = int(idx[r_i, s_i].item())
                    gu = F.linear(x_flat[r_i : r_i + 1], ex.gate_up_proj[e_id].float())
                    g_e, u_e = gu.chunk(2, dim=-1)
                    a_e = (F.silu(g_e) * u_e) * w[r_i, s_i]
                    dense_act[r_i, e_id * I : (e_id + 1) * I] = a_e[0]
                    eo = F.linear(a_e, ex.down_proj[e_id].float())[0]
                    expert_out[r_i, s_i] = eo
                    expert_norm[r_i, e_id] = eo.norm()

            if has_shared:
                sh = mlp.shared_expert
                sh_act = F.silu(sh.gate_proj(x_flat)) * sh.up_proj(x_flat)
                if hasattr(mlp, "shared_expert_gate") and mlp.shared_expert_gate is not None:
                    sh_act = sh_act * torch.sigmoid(mlp.shared_expert_gate(x_flat))
                dense_act[:, E * I :] = sh_act
                captured[f"blocks.{l}.mlp.shared.act"] = sh_act.reshape(B, T, sh_dim).numpy()

            captured[f"blocks.{l}.mlp.act"] = dense_act.reshape(B, T, -1).numpy()
            captured[f"blocks.{l}.mlp.expert_out"] = expert_out.reshape(B, T, top_k, -1).numpy()
            captured[f"blocks.{l}.mlp.expert_norm"] = expert_norm.reshape(B, T, E).numpy()

    return captured, tapped


def _check_moe_family(fixture_name: str, is_qwen3_5: bool, tokens: list[int]) -> None:
    path = ensure_fixture(fixture_name)
    hf_model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    lp_model = melatonin.Model.load(str(path))

    hf_sites, tapped = _capture_moe_sites(hf_model, torch.tensor([tokens], dtype=torch.long), is_qwen3_5=is_qwen3_5)
    _, lp_sites = run_melatonin_all_sites(lp_model, tokens)
    compare_site_dicts(hf_sites, lp_sites, max_abs_tol=1e-4, min_cos_tol=0.99999, label=fixture_name)

    check_kv_or_recurrent_decode_parity(lp_model, tokens, label=fixture_name, max_abs_tol=1e-4)
    check_greedy_parity(hf_model, lp_model, tokens[:4], steps=16, label=fixture_name)

    # Direct neuron_lens.experts unit parity (Routed.dense() and experts.outputs(..., norms=True))
    nl = try_import_neuron_lens()
    if nl is not None:
        _, _, experts_mod = nl
        B, T = 1, len(tokens)
        for l, r in tapped.items():
            nl_dense = r.dense().reshape(B, T, -1).numpy()
            act_diff = float(np.max(np.abs(lp_sites[f"blocks.{l}.mlp.act"] - nl_dense)))
            with torch.no_grad():
                nl_norms_flat = experts_mod.outputs(hf_model.model.layers[l].mlp, r.expert, r.act, norms=True)
            nl_norms = np.zeros((B * T, r.E), dtype=np.float32)
            nl_norms[r.rows.numpy(), r.expert.numpy()] = nl_norms_flat.numpy()
            nl_norms = nl_norms.reshape(B, T, r.E)
            norm_diff = float(np.max(np.abs(lp_sites[f"blocks.{l}.mlp.expert_norm"] - nl_norms)))
            print(
                f"[{fixture_name} neuron-lens.experts L{l}] mlp.act max_abs={act_diff:.3e}, "
                f"expert_norm max_abs={norm_diff:.3e}"
            )
            assert act_diff < 1e-5 and norm_diff < 1e-5

    # Hook parity 1: Expert zero-ablation via blocks.0.mlp.expert_norm
    # Pick an expert that is actually routed at multiple positions in layer 0
    indices_l0 = lp_sites["blocks.0.mlp.router_indices"].astype(np.int64).ravel()
    target_expert = int(np.bincount(indices_l0).argmax())
    mlp0 = hf_model.model.layers[0].mlp

    def _ablate_expert_hook(m, args, out):
        # Zero routing weight for target_expert in HF's experts call
        x, idx, w = args
        w_mod = w.masked_fill(idx == target_expert, 0.0)
        return (x, idx, w_mod)

    h_exp = mlp0.experts.register_forward_pre_hook(lambda m, args: _ablate_expert_hook(m, args, None))
    try:
        hf_exp_ab = run_hf_logits(hf_model, tokens)
    finally:
        h_exp.remove()
    hp_exp = melatonin.HookProgram()
    hp_exp.set_units("blocks.0.mlp.expert_norm", [target_expert], 0.0)
    lp_exp_ab = np.asarray(lp_model.forward(tokens, hooks=hp_exp).logits)
    diff_exp = float(np.max(np.abs(hf_exp_ab - lp_exp_ab)))
    delta_exp = float(np.max(np.abs(hf_exp_ab - hf_sites["logits"])))
    print(f"[{fixture_name} hook expert-ablation e={target_expert}] max_abs={diff_exp:.3e} (effect={delta_exp:.3e})")
    assert diff_exp < 1e-4 and delta_exp > 1e-4

    # Hook parity 2: MoE neuron zero-ablation via blocks.0.mlp.act (routed neuron + shared neuron if present)
    E = mlp0.experts.num_experts
    I = mlp0.experts.intermediate_dim
    ablate_neurons = [target_expert * I + 0, target_expert * I + 3]
    has_shared = hasattr(mlp0, "shared_expert") and mlp0.shared_expert is not None
    if has_shared:
        ablate_neurons.append(E * I + 2)

    def _manual_mlp_neuron_ablation(m, args, out):
        x = args[0]
        B_, T_, D_ = x.shape
        xf = x.reshape(-1, D_)
        _, w, idx = m.gate(xf)
        out_routed = torch.zeros_like(xf)
        for r_i in range(xf.shape[0]):
            for s_i in range(idx.shape[1]):
                e_id = int(idx[r_i, s_i].item())
                gu = F.linear(xf[r_i : r_i + 1], m.experts.gate_up_proj[e_id])
                g_e, u_e = gu.chunk(2, dim=-1)
                a_e = (F.silu(g_e) * u_e) * w[r_i, s_i]
                if e_id == target_expert:
                    a_e = a_e.clone()
                    a_e[:, [0, 3]] = 0.0
                out_routed[r_i] += F.linear(a_e, m.experts.down_proj[e_id])[0]
        if has_shared:
            sh = m.shared_expert
            sh_a = (F.silu(sh.gate_proj(xf)) * sh.up_proj(xf)).clone()
            sh_a[:, 2] = 0.0
            sh_o = sh.down_proj(sh_a)
            if hasattr(m, "shared_expert_gate") and m.shared_expert_gate is not None:
                sh_o = torch.sigmoid(m.shared_expert_gate(xf)) * sh_o
            out_routed = out_routed + sh_o
        return out_routed.reshape(B_, T_, D_)

    h_neu = mlp0.register_forward_hook(_manual_mlp_neuron_ablation)
    try:
        hf_neu_ab = run_hf_logits(hf_model, tokens)
    finally:
        h_neu.remove()
    hp_neu = melatonin.HookProgram()
    hp_neu.set_units("blocks.0.mlp.act", ablate_neurons, 0.0)
    lp_neu_ab = np.asarray(lp_model.forward(tokens, hooks=hp_neu).logits)
    diff_neu = float(np.max(np.abs(hf_neu_ab - lp_neu_ab)))
    print(f"[{fixture_name} hook moe-neuron-ablation] max_abs={diff_neu:.3e}, cos={cos_sim(hf_neu_ab, lp_neu_ab):.8f}")
    assert diff_neu < 1e-4


def test_qwen3_moe_tiny_parity() -> None:
    _check_moe_family("qwen3_moe_tiny", is_qwen3_5=False, tokens=[2, 17, 55, 111, 8, 92])


def test_qwen3_5_moe_tiny_parity() -> None:
    _check_moe_family("qwen3_5_moe_tiny", is_qwen3_5=True, tokens=[6, 29, 77, 140, 11, 203])
