"""Live parity tests for Sprout (tiny + real 1.1 bTGA/bGDN) against `sprout-lm`."""

from __future__ import annotations

import os
import pathlib
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import melatonin  # noqa: E402
from _parity_helpers import (  # noqa: E402
    check_fast_path_parity,
    check_greedy_parity,
    check_kv_or_recurrent_decode_parity,
    check_q4_parity,
    compare_site_dicts,
    ensure_fixture,
    run_hf_logits,
    run_melatonin_all_sites,
)

hf = pytest.importorskip("sprout.hf", reason="sprout-lm unavailable")


def _load(path: pathlib.Path) -> Any:
    config = hf.SproutConfig.from_pretrained(path)
    return hf.load_sprout_checkpoint(
        path / "model.safetensors", config=config, dtype=torch.float32, attn_implementation="eager"
    ).eval()


def _capture_sites(model: Any, input_ids: torch.Tensor) -> dict[str, np.ndarray]:
    """Every melatonin site of a Sprout model, from the reference modules."""
    got: dict[str, np.ndarray] = {}
    inputs: dict[int, torch.Tensor] = {}
    handles: list[Any] = []
    stack = model.model

    def save(name: str, tensor: torch.Tensor) -> None:
        got[name] = tensor.detach().cpu().float().numpy()

    def on(module: torch.nn.Module, name: str, change: Any = lambda o: o) -> None:
        handles.append(module.register_forward_hook(lambda m, i, o: save(name, change(o))))

    def before(module: torch.nn.Module, name: str, change: Any = lambda args: args[0]) -> None:
        handles.append(module.register_forward_pre_hook(lambda m, args: save(name, change(args))))

    def router(module: torch.nn.Module, weights: str, mixture: str) -> None:
        on(module, weights, lambda o: o[1].movedim(0, -1))
        on(module, mixture, lambda o: o[0])

    on(stack.embed_tokens, "embed")
    on(stack.norm, "norm_final")
    router(stack.readout_router, "route_final", "resid_final")
    for l, layer in enumerate(stack.layers):
        at = f"blocks.{l}."
        if layer.attn_router is None:
            before(layer.input_layernorm, at + "resid_pre")
        else:
            router(layer.attn_router, at + "route_pre", at + "resid_pre")
        router(layer.mlp_router, at + "route_mid", at + "resid_mid")
        before(layer.mlp_router, at + "cell_mid", lambda args: args[0][-1])
        on(layer.input_layernorm, at + "ln1.out")
        on(layer.post_attention_layernorm, at + "ln2.out")
        before(layer.mlp.down_proj, at + "mlp.act")
        on(layer.mlp, at + "mlp.out", lambda o, layer=layer: o * layer.mlp_gain())
        on(layer, at + "resid_post", lambda o: o[0])
        if hasattr(layer, "self_attn"):
            sa = layer.self_attn
            on(sa.q_norm, at + "attn.q")
            on(sa.k_norm, at + "attn.k")
            on(sa.v_proj, at + "attn.v", lambda o, sa=sa: o.view(*o.shape[:-1], sa.num_kv_heads, sa.head_dim))
            on(sa.attn_gate, at + "attn.gate")
            on(sa, at + "attn.pattern", lambda o: o[1])
            out = sa.o_proj
        else:
            on(layer.linear_attn.g_proj, at + "attn.gate")
            handles.append(
                layer.linear_attn.g_proj.register_forward_pre_hook(
                    lambda m, args, l=l: inputs.__setitem__(l, args[0].detach())
                )
            )
            out = layer.linear_attn.o_proj
        before(out, at + "attn.z")
        on(out, at + "attn.out", lambda o, layer=layer: o * layer.attn_gain())

    try:
        with torch.no_grad():
            save("logits", model(input_ids=input_ids, output_attentions=True, use_cache=False).logits)
    finally:
        for h in handles:
            h.remove()

    with torch.no_grad():
        for l, layer in enumerate(stack.layers):
            h = torch.from_numpy(got[f"blocks.{l}.ln2.out"])
            save(f"blocks.{l}.mlp.gate", layer.mlp.gate_proj(h))
            save(f"blocks.{l}.mlp.up", layer.mlp.up_proj(h))
            at = f"blocks.{l}.attn."
            if hasattr(layer, "self_attn"):
                sa = layer.self_attn
                q = torch.from_numpy(got[at + "q"])
                save(at + "q_map", torch.einsum("bthi,hij->bthj", q, sa.qk_bilinear))
                v = torch.from_numpy(got[at + "v"]).transpose(1, 2)
                v = v.repeat_interleave(sa.num_key_value_groups, dim=1)
                z = torch.from_numpy(got[at + "pattern"]) @ v
                save(at + "z_pre_gate", z.transpose(1, 2).flatten(2))
                continue
            la, x = layer.linear_attn, inputs[l]
            B, T, _ = x.shape
            hk, hv, dk, dv = la.num_k_heads, la.num_v_heads, la.head_k_dim, la.head_v_dim
            qkv = torch.cat([la.q_proj(x), la.k_proj(x), la.v_proj(x)], -1).transpose(1, 2)
            cw = la.conv1d.weight
            conv = F.conv1d(F.pad(qkv, (cw.shape[-1] - 1, 0)), cw, groups=cw.shape[0]).transpose(1, 2)
            q, k, v = F.silu(conv).split((hk * dk, hk * dk, hv * dv), -1)
            unit = lambda y: y * torch.rsqrt(y.square().sum(-1, keepdim=True) + 1e-6)  # noqa: E731
            q, k = unit(q.reshape(B, T, hk, dk)) * dk**-0.5, unit(k.reshape(B, T, hk, dk))
            q_map = torch.einsum("bthi,hij->bthj", q, la.qk_bilinear)
            beta = 2.0 * la.b_proj(x).sigmoid()
            decay = -la.A_log.exp() * F.softplus(la.a_proj(x) + la.dt_bias)
            v = v.reshape(B, T, hv, dv)
            qh, kh = (y.repeat_interleave(hv // hk, 2) for y in (q_map, k))
            S = torch.zeros(B, hv, dk, dv)
            o = torch.empty(B, T, hv, dv)
            for t in range(T):
                S = S * decay[:, t, :, None, None].exp()
                u = (v[:, t] - torch.einsum("bvd,bvdj->bvj", kh[:, t], S)) * beta[:, t, :, None]
                S = S + kh[:, t, :, :, None] * u[:, :, None, :]
                o[:, t] = torch.einsum("bvd,bvdj->bvj", qh[:, t], S)
            for name, value in (("conv_out", conv), ("q", q), ("q_map", q_map), ("k", k), ("v", v)):
                save(at + name, value)
            for name, value in (("beta", beta), ("decay", decay), ("o", o)):
                save(at + name, value)
    return got


def _check(ref: Any, lp: melatonin.Model, tokens: list[int], label: str, tol: float, cos: float) -> None:
    sites = _capture_sites(ref, torch.tensor([tokens]))
    logits, got = run_melatonin_all_sites(lp, tokens)
    assert set(got) == set(sites), sorted(set(got) ^ set(sites))
    compare_site_dicts(sites, got, max_abs_tol=tol, min_cos_tol=cos, label=label, rel_tol=1e-3)
    # Unhooked, the fused kernels run instead.
    fused = np.asarray(lp.forward(tokens).logits)
    print(f"[{label}] hooked vs fused logits: {np.abs(fused - logits).max():.3e}")
    assert np.abs(fused - logits).max() < tol
    check_kv_or_recurrent_decode_parity(lp, tokens, label=label, max_abs_tol=tol)


def test_sprout_tiny_parity(tmp_path: pathlib.Path) -> None:
    path = ensure_fixture("sprout_tiny")
    ref, lp = _load(path), melatonin.Model.load(str(path))
    tokens = [4, 15, 33, 72, 9, 108, 211, 6, 77, 140, 3]
    _check(ref, lp, tokens, "sprout_tiny", 1e-4, 0.99999)
    check_greedy_parity(ref, lp, tokens[:4], steps=16, label="sprout_tiny")
    for dtype in ("f32", "f16"):
        check_fast_path_parity(melatonin.Model.load(str(path), dtype), tokens, f"sprout_tiny {dtype}")
    check_q4_parity(path, tmp_path, tokens, "sprout_tiny")


def test_sprout_heads_hand_out_their_maps() -> None:
    path = ensure_fixture("sprout_tiny")
    ref, lp = _load(path), melatonin.Model.load(str(path))
    for l, layer in enumerate(ref.model.layers):
        softmax = hasattr(layer, "self_attn")
        attn = layer.self_attn if softmax else layer.linear_attn
        groups = 1 if softmax else attn.num_v_heads // attn.num_k_heads
        maps = attn.qk_bilinear.detach().float().numpy()
        heads = list(range(len(maps) * groups))
        assert np.array_equal(lp.head_weights(l, heads)["qk_map"], maps[[h // groups for h in heads]])


def test_sprout_writes_reach_what_they_name() -> None:
    path = ensure_fixture("sprout_tiny")
    ref, lp = _load(path), melatonin.Model.load(str(path))
    tokens = [4, 15, 33, 72, 9, 108, 211, 6]
    d = ref.config.hidden_size
    push = torch.randn(d, generator=torch.Generator().manual_seed(3))

    def reference(module: torch.nn.Module, change: Any, before: bool = False) -> np.ndarray:
        if before:
            handle = module.register_forward_pre_hook(lambda m, args: change(args))
        else:
            handle = module.register_forward_hook(lambda m, i, o: change(o))
        try:
            return run_hf_logits(ref, tokens)
        finally:
            handle.remove()

    def melatonin_add(site: str) -> np.ndarray:
        hooks = melatonin.HookProgram()
        hooks.add(site, push.numpy(), 1.0)
        return np.asarray(lp.forward(tokens, hooks=hooks).logits)

    layers = ref.model.layers
    plain = run_hf_logits(ref, tokens)
    cases = {
        # What one sublayer reads: nothing else gets it, not even where it is the embedding itself.
        "blocks.0.resid_pre": reference(layers[0].input_layernorm, lambda a: (a[0] + push,), True),
        "blocks.3.resid_pre": reference(layers[3].input_layernorm, lambda a: (a[0] + push,), True),
        "blocks.2.resid_mid": reference(layers[2].post_attention_layernorm, lambda a: (a[0] + push,), True),
        # The running cell: every later sublayer's sources hold it.
        "blocks.1.resid_post": reference(layers[1], lambda o: (o[0] + push, o[1])),
        "blocks.2.resid_post": reference(layers[2], lambda o: (o[0] + push, o[1])),
        "embed": reference(ref.model.embed_tokens, lambda o: o + push),
        "resid_final": reference(ref.model.norm, lambda a: (a[0] + push,), True),
    }
    for site, want in cases.items():
        got = melatonin_add(site)
        diff, moved = np.abs(got - want).max(), np.abs(want - plain).max()
        print(f"[sprout_tiny write {site}] max_abs={diff:.3e} (moved {moved:.2e})")
        assert diff < 2e-4 and moved > 1e-2

    # The router's own weights: a source set to nothing takes no part in what the sublayer reads.
    for site, module in (("blocks.3.route_pre", layers[3].attn_router), ("route_final", ref.model.readout_router)):
        sources: list[torch.Tensor] = []
        keep = module.register_forward_pre_hook(lambda m, args: sources.extend(args[0]))

        def cut(o: Any) -> Any:  # (the reference stacks its weights by source)
            w = o[1].clone()
            w[1] = 0.0
            return sum(w[i, ..., None] * s for i, s in enumerate(sources)), w

        want = reference(module, cut)
        keep.remove()
        hooks = melatonin.HookProgram()
        hooks.set_units(site, [1], 0.0)
        got = np.asarray(lp.forward(tokens, hooks=hooks).logits)
        print(f"[sprout_tiny cut {site}] max_abs={np.abs(got - want).max():.3e}")
        assert np.abs(got - want).max() < 2e-4 and np.abs(want - plain).max() > 1e-2


def test_sprout_real_parity() -> None:
    """The published checkpoint, converted by `scripts/convert_sprout.py` (SPROUT_DIR names the folder)."""
    path = pathlib.Path(os.environ.get("SPROUT_DIR", ""))
    if not (path / "config.json").exists():
        pytest.skip("SPROUT_DIR does not hold a converted Sprout")
    ref, lp = _load(path), melatonin.Model.load(str(path))
    tokens = [510, 5347, 273, 6181, 310, 7785, 13, 285]
    _check(ref, lp, tokens, "sprout-1.1", 3e-3, 0.9999)
    check_greedy_parity(ref, lp, tokens, steps=32, label="sprout-1.1")
    check_fast_path_parity(lp, tokens, "sprout-1.1", max_abs_tol=2e-3)
