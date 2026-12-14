"""Live parity harness comparing melatonin (WebGPU/Metal) against HF transformers (fp32 CPU)."""

from __future__ import annotations

import os
import pathlib
from typing import Any

import numpy as np
import pytest
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import melatonin  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "fixtures"


def ensure_fixtures() -> tuple[pathlib.Path, pathlib.Path]:
    tiny = FIXTURES / "qwen3_tiny"
    tied = FIXTURES / "qwen3_tiny_tied"
    if not (tiny / "config.json").exists() or not (tied / "config.json").exists():
        import sys

        sys.path.insert(0, str(ROOT / "scripts"))
        import make_fixtures

        make_fixtures.main()
    return tiny, tied


def qwen3_06b_dir() -> pathlib.Path:
    return pathlib.Path(snapshot_download("Qwen/Qwen3-0.6B", local_files_only=True))


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


def capture_hf_qwen3_sites(
    hf_model: torch.nn.Module,
    input_ids: torch.Tensor,
) -> dict[str, np.ndarray]:
    """Run HF Qwen3ForCausalLM in eager fp32 and capture every melatonin site."""
    captured: dict[str, np.ndarray] = {}
    handles: list[Any] = []
    cfg = hf_model.config
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", cfg.hidden_size // n_heads)

    def save(name: str, tensor: torch.Tensor) -> None:
        captured[name] = tensor.detach().cpu().float().numpy()

    handles.append(
        hf_model.model.embed_tokens.register_forward_hook(lambda m, i, o: save("embed", o))
    )
    handles.append(
        hf_model.model.norm.register_forward_hook(lambda m, i, o: save("norm_final", o))
    )

    # Capture rotary cos/sin so we can compute exact post-RoPE q_rot/k_rot
    rope_cs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    handles.append(
        hf_model.model.rotary_emb.register_forward_hook(
            lambda m, i, o: rope_cs.__setitem__("cs", o)
        )
    )

    for l, layer in enumerate(hf_model.model.layers):
        handles.append(
            layer.register_forward_pre_hook(
                lambda m, args, l=l: save(f"blocks.{l}.resid_pre", args[0])
            )
        )
        handles.append(
            layer.input_layernorm.register_forward_hook(
                lambda m, i, o, l=l: save(f"blocks.{l}.ln1.out", o)
            )
        )
        handles.append(
            layer.self_attn.q_norm.register_forward_hook(
                lambda m, i, o, l=l: save(f"blocks.{l}.attn.q", o)
            )
        )
        handles.append(
            layer.self_attn.k_norm.register_forward_hook(
                lambda m, i, o, l=l: save(f"blocks.{l}.attn.k", o)
            )
        )
        handles.append(
            layer.self_attn.v_proj.register_forward_hook(
                lambda m, i, o, l=l: save(
                    f"blocks.{l}.attn.v", o.view(*o.shape[:-1], n_kv, hd)
                )
            )
        )

        def capture_attn(m, args, out, l=l):
            attn_out, attn_weights = out
            save(f"blocks.{l}.attn.out", attn_out)
            if attn_weights is not None:
                save(f"blocks.{l}.attn.pattern", attn_weights)

        handles.append(layer.self_attn.register_forward_hook(capture_attn))
        handles.append(
            layer.self_attn.o_proj.register_forward_pre_hook(
                lambda m, args, l=l: save(f"blocks.{l}.attn.z", args[0])
            )
        )
        handles.append(
            layer.post_attention_layernorm.register_forward_pre_hook(
                lambda m, args, l=l: save(f"blocks.{l}.resid_mid", args[0])
            )
        )
        handles.append(
            layer.post_attention_layernorm.register_forward_hook(
                lambda m, i, o, l=l: save(f"blocks.{l}.ln2.out", o)
            )
        )
        handles.append(
            layer.mlp.gate_proj.register_forward_hook(
                lambda m, i, o, l=l: save(f"blocks.{l}.mlp.gate", o)
            )
        )
        handles.append(
            layer.mlp.up_proj.register_forward_hook(
                lambda m, i, o, l=l: save(f"blocks.{l}.mlp.up", o)
            )
        )
        handles.append(
            layer.mlp.down_proj.register_forward_pre_hook(
                lambda m, args, l=l: save(f"blocks.{l}.mlp.act", args[0])
            )
        )
        handles.append(
            layer.mlp.down_proj.register_forward_hook(
                lambda m, i, o, l=l: save(f"blocks.{l}.mlp.out", o)
            )
        )
        handles.append(
            layer.register_forward_hook(
                lambda m, i, o, l=l: save(
                    f"blocks.{l}.resid_post", o[0] if isinstance(o, tuple) else o
                )
            )
        )

    try:
        with torch.no_grad():
            out = hf_model(input_ids=input_ids, output_attentions=True, use_cache=False)
            save("logits", out.logits)
    finally:
        for h in handles:
            h.remove()

    # Derive q_rot and k_rot using HF's own apply_rotary_pos_emb
    cos, sin = rope_cs["cs"]
    for l in range(cfg.num_hidden_layers):
        q = torch.from_numpy(captured[f"blocks.{l}.attn.q"]).transpose(1, 2)
        k = torch.from_numpy(captured[f"blocks.{l}.attn.k"]).transpose(1, 2)
        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
        captured[f"blocks.{l}.attn.q_rot"] = q_rot.transpose(1, 2).contiguous().numpy()
        captured[f"blocks.{l}.attn.k_rot"] = k_rot.transpose(1, 2).contiguous().numpy()

    return captured


def check_all_sites_parity(
    model_dir: pathlib.Path,
    token_ids: list[int],
    max_abs_tol: float,
    min_cos_tol: float,
    label: str,
) -> dict[str, tuple[float, float]]:
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
    ).eval()
    lp_model = melatonin.Model.load(str(model_dir))

    ids_t = torch.tensor([token_ids], dtype=torch.long)
    hf_sites = capture_hf_qwen3_sites(hf_model, ids_t)

    hooks = melatonin.HookProgram()
    site_names = lp_model.site_names()
    for name in site_names:
        hooks.read(name)

    lp_out = lp_model.forward(token_ids, hooks=hooks, return_logits=True)

    # Aggregate worst error by site suffix (e.g. "mlp.act", "resid_post")
    by_suffix: dict[str, tuple[float, float, float]] = {}
    for name in site_names:
        assert name in hf_sites, f"HF capture missing site {name}"
        assert name in lp_out.reads, f"melatonin reads missing site {name}"
        a = lp_out.reads[name]
        b = hf_sites[name]
        assert a.shape == b.shape, f"site {name}: melatonin {a.shape} != HF {b.shape}"
        max_abs = float(np.max(np.abs(a - b)))
        max_mag = float(np.max(np.abs(b)))
        c = cos_sim(a, b)
        suffix = name.split(".", 2)[2] if name.startswith("blocks.") else name
        prev_abs, prev_mag, prev_cos = by_suffix.get(suffix, (0.0, 0.0, 1.0))
        by_suffix[suffix] = (max(prev_abs, max_abs), max(prev_mag, max_mag), min(prev_cos, c))
        assert max_abs <= max_abs_tol, (
            f"[{label}] site {name}: max_abs={max_abs:.3e} > {max_abs_tol:.3e} (cos={c:.7f})"
        )
        assert c >= min_cos_tol, (
            f"[{label}] site {name}: cos={c:.7f} < {min_cos_tol:.7f} (max_abs={max_abs:.3e})"
        )

    print(f"\n=== Per-site worst parity ({label}, {len(site_names)} sites) ===")
    for suffix, (ma, mm, cs) in by_suffix.items():
        rel = ma / mm if mm > 0 else 0.0
        print(f"  {suffix:<16s}  max_abs={ma:.3e}  max_mag={mm:8.2f}  rel={rel:.2e}  min_cos={cs:.8f}")

    return by_suffix


def check_hook_interventions(
    model_dir: pathlib.Path,
    token_ids: list[int],
    layer_idx: int,
    tol: float,
    label: str,
) -> None:
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
    ).eval()
    lp_model = melatonin.Model.load(str(model_dir))
    cfg = hf_model.config
    ids_t = torch.tensor([token_ids], dtype=torch.long)
    rng = np.random.default_rng(7)
    d = cfg.hidden_size
    ff = cfg.intermediate_size
    n_heads = cfg.num_attention_heads
    hd = getattr(cfg, "head_dim", d // n_heads)

    # 1. Residual add at blocks.{L}.resid_mid (positions [1, 3])
    # Mutate args[0] in-place so both `residual` and `post_attention_layernorm`'s input see the edit.
    vec = rng.standard_normal(d).astype(np.float32) * 0.5
    scale = 0.75
    pos = [1, 3]
    hf_down: dict[str, np.ndarray] = {}

    def hf_resid_add(m, args):
        args[0][:, pos, :] += scale * torch.from_numpy(vec)

    h1 = hf_model.model.layers[layer_idx].post_attention_layernorm.register_forward_pre_hook(
        hf_resid_add
    )
    h2 = hf_model.model.layers[layer_idx].register_forward_hook(
        lambda m, i, o: hf_down.__setitem__(
            "resid_post", (o[0] if isinstance(o, tuple) else o).detach().cpu().numpy()
        )
    )
    with torch.no_grad():
        hf_logits = hf_model(ids_t).logits.numpy()
    h1.remove()
    h2.remove()

    prog = melatonin.HookProgram()
    prog.add(f"blocks.{layer_idx}.resid_mid", vec, scale=scale, positions=pos)
    prog.read(f"blocks.{layer_idx}.resid_post")
    lp_res = lp_model.forward(token_ids, hooks=prog)
    lp_logits = lp_res.logits
    err_down = float(np.max(np.abs(lp_res.reads[f"blocks.{layer_idx}.resid_post"] - hf_down["resid_post"])))
    err_add = float(np.max(np.abs(lp_logits - hf_logits)))
    cos_add = cos_sim(lp_logits, hf_logits)
    print(f"[{label}] hook resid_add:        logits max_abs={err_add:.3e} cos={cos_add:.8f}  resid_post max_abs={err_down:.3e}")
    assert err_add <= tol and err_down <= tol and cos_add >= 0.99999

    # 2. Neuron mean-ablation at blocks.{L}.mlp.act (sequence mean computed on GPU)
    neurons = [0, 3, 7, min(15, ff - 1)]

    def hf_neuron_mean_ablate(m, args):
        x = args[0].clone()
        means = x[:, :, neurons].mean(dim=(0, 1), keepdim=True)
        x[:, :, neurons] = means
        return (x,) + args[1:]

    h = hf_model.model.layers[layer_idx].mlp.down_proj.register_forward_pre_hook(
        hf_neuron_mean_ablate
    )
    with torch.no_grad():
        hf_logits = hf_model(ids_t).logits.numpy()
    h.remove()

    prog = melatonin.HookProgram()
    prog.mean_ablate_units(f"blocks.{layer_idx}.mlp.act", neurons, unit_width=1)
    lp_logits = lp_model.forward(token_ids, hooks=prog).logits
    err_mean = float(np.max(np.abs(lp_logits - hf_logits)))
    cos_mean = cos_sim(lp_logits, hf_logits)
    print(f"[{label}] hook neuron_mean_abl:  max_abs={err_mean:.3e}  cos={cos_mean:.8f}")
    assert err_mean <= tol and cos_mean >= 0.99999

    # 3. Head zero-ablation at blocks.{L}.attn.z
    heads = [0, min(2, n_heads - 1)]

    def hf_head_zero_ablate(m, args):
        x = args[0].clone()
        for head in heads:
            x[:, :, head * hd : (head + 1) * hd] = 0.0
        return (x,) + args[1:]

    h = hf_model.model.layers[layer_idx].self_attn.o_proj.register_forward_pre_hook(
        hf_head_zero_ablate
    )
    with torch.no_grad():
        hf_logits = hf_model(ids_t).logits.numpy()
    h.remove()

    prog = melatonin.HookProgram()
    prog.set_units(f"blocks.{layer_idx}.attn.z", heads, 0.0, unit_width=hd)
    lp_logits = lp_model.forward(token_ids, hooks=prog).logits
    err_head = float(np.max(np.abs(lp_logits - hf_logits)))
    cos_head = cos_sim(lp_logits, hf_logits)
    print(f"[{label}] hook head_zero_abl:    max_abs={err_head:.3e}  cos={cos_head:.8f}")
    assert err_head <= tol and cos_head >= 0.99999

    # 4. Dual-frame subspace project-out (Mahalanobis-orthonormal R != W, R @ W^T = I_3)
    rank = 3
    A = rng.standard_normal((rank, d)).astype(np.float64)
    M_diag = np.exp(rng.standard_normal(d) * 0.5)  # positive diagonal metric
    # Build biorthogonal R, W with R @ W^T = I_rank and R != W
    Q, _ = np.linalg.qr((A * np.sqrt(M_diag)).T)  # [d, rank]
    R = (Q.T * np.sqrt(M_diag)).astype(np.float32)  # [rank, d]
    W = (Q.T / np.sqrt(M_diag)).astype(np.float32)  # [rank, d]
    assert np.allclose(R @ W.T, np.eye(rank), atol=1e-5)

    def hf_project_out(m, args, out):
        t = out[0] if isinstance(out, tuple) else out
        x = t.clone()
        Rt = torch.from_numpy(R)
        Wt = torch.from_numpy(W)
        coeffs = torch.matmul(x, Rt.T)
        x = x - torch.matmul(coeffs, Wt)
        return (x,) + out[1:] if isinstance(out, tuple) else x

    h = hf_model.model.layers[layer_idx].register_forward_hook(hf_project_out)
    with torch.no_grad():
        hf_logits = hf_model(ids_t).logits.numpy()
    h.remove()

    prog = melatonin.HookProgram()
    prog.project_out(f"blocks.{layer_idx}.resid_post", R, W, scale=1.0)
    lp_logits = lp_model.forward(token_ids, hooks=prog).logits
    err_proj = float(np.max(np.abs(lp_logits - hf_logits)))
    cos_proj = cos_sim(lp_logits, hf_logits)
    print(f"[{label}] hook dual_project_out: max_abs={err_proj:.3e}  cos={cos_proj:.8f}")
    assert err_proj <= tol and cos_proj >= 0.99999

    # 5. GPU-cached activation patching (prompt A -> prompt B)
    alt_ids = [(t + 5) % cfg.vocab_size for t in token_ids]
    prog_cap = melatonin.HookProgram()
    prog_cap.cache_to_gpu(f"blocks.{layer_idx}.resid_mid", "src_mid")
    cap_out = lp_model.forward(token_ids, hooks=prog_cap, return_logits=False)
    src_gpu = cap_out.gpu_cache["src_mid"]
    src_np = src_gpu.to_numpy()

    def hf_patch(m, args):
        args[0][:, [0, 2], :] = torch.from_numpy(src_np[:, [0, 2], :])

    h = hf_model.model.layers[layer_idx].post_attention_layernorm.register_forward_pre_hook(hf_patch)
    with torch.no_grad():
        hf_logits = hf_model(torch.tensor([alt_ids], dtype=torch.long)).logits.numpy()
    h.remove()

    prog_patch = melatonin.HookProgram()
    prog_patch.patch_gpu(f"blocks.{layer_idx}.resid_mid", src_gpu, alpha=1.0, positions=[0, 2])
    lp_logits = lp_model.forward(alt_ids, hooks=prog_patch).logits
    err_patch = float(np.max(np.abs(lp_logits - hf_logits)))
    cos_patch = cos_sim(lp_logits, hf_logits)
    print(f"[{label}] hook gpu_patch:        max_abs={err_patch:.3e}  cos={cos_patch:.8f}")
    assert err_patch <= tol and cos_patch >= 0.99999


def check_greedy_32(model_dir: pathlib.Path, prompt_ids: list[int], label: str) -> None:
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
    ).eval()
    lp_model = melatonin.Model.load(str(model_dir))

    with torch.no_grad():
        hf_gen = hf_model.generate(
            torch.tensor([prompt_ids], dtype=torch.long),
            max_new_tokens=32,
            do_sample=False,
            use_cache=True,
        )[0, len(prompt_ids) :].tolist()

    lp_gen = lp_model.generate_greedy(prompt_ids, max_new_tokens=32)
    print(f"[{label}] greedy 32 tokens match: {lp_gen == hf_gen}")
    assert lp_gen == hf_gen, f"[{label}] greedy mismatch:\n  melatonin: {lp_gen}\n  hf:    {hf_gen}"


def test_qwen3_tiny_all_sites_and_hooks_and_greedy() -> None:
    tiny, tied = ensure_fixtures()
    prompt = [1, 17, 42, 99, 5, 128, 7]

    check_all_sites_parity(tiny, prompt, max_abs_tol=1e-4, min_cos_tol=0.999999, label="qwen3_tiny")
    check_all_sites_parity(
        tied, [2, 11, 33, 50, 9], max_abs_tol=1e-4, min_cos_tol=0.999999, label="qwen3_tiny_tied"
    )
    check_hook_interventions(tiny, prompt, layer_idx=1, tol=1e-4, label="qwen3_tiny")
    check_greedy_32(tiny, prompt, label="qwen3_tiny")
    check_greedy_32(tied, [2, 11, 33, 50, 9], label="qwen3_tiny_tied")


def test_qwen3_tiny_custom_wgsl_stateful_and_unit_reads() -> None:
    tiny, _ = ensure_fixtures()
    lp_model = melatonin.Model.load(str(tiny))
    prompt = [1, 17, 42, 99, 5]

    # Verify gathered unit reads match full site slice
    prog = melatonin.HookProgram()
    prog.read("blocks.1.mlp.act", tag="full_mlp")
    prog.read_units("blocks.1.mlp.act", [2, 9, 17], unit_width=1, tag="units_mlp", positions=[1, 4])
    prog.read("blocks.1.attn.z", tag="full_z")
    prog.read_units("blocks.1.attn.z", [0, 3], unit_width=32, tag="heads_z", positions="last")
    out = lp_model.forward(prompt, hooks=prog, return_logits=False)
    np.testing.assert_allclose(
        out.reads["units_mlp"],
        out.reads["full_mlp"][:, [1, 4], :][:, :, [2, 9, 17]],
        atol=1e-6,
    )
    z = out.reads["full_z"].reshape(1, len(prompt), 4, 32)
    np.testing.assert_allclose(out.reads["heads_z"], z[:, [-1], :, :][:, :, [0, 3], :], atol=1e-6)

    # Verify custom WGSL + persistent GPU StateBank across prefill & decode without pipeline churn
    custom_src = """
struct HookContext {
    batch: u32, seq_len: u32, dim: u32, pos_offset: u32,
    phase: u32, step: u32, pos_start: u32, pos_end: u32,
};
@group(0) @binding(0) var<storage, read_write> site_data: array<f32>;
@group(0) @binding(1) var<uniform> ctx: HookContext;
@group(0) @binding(2) var<storage, read> params: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < ctx.batch * ctx.seq_len * ctx.dim) {
        site_data[idx] += params[0] * state[0];
    }
    if (idx == 0u) {
        state[0] = state[0] + 1.0;
    }
}
"""
    session = lp_model.new_session(max_seq=32)
    session.set_state("counter", np.array([2.0], dtype=np.float32))

    prog_s = melatonin.HookProgram()
    prog_s.read("blocks.0.resid_mid", tag="before")
    prog_s.custom_wgsl(
        "blocks.0.resid_mid",
        custom_src,
        params=np.array([0.5], dtype=np.float32),
        state_slot="counter",
    )
    prog_s.read("blocks.0.resid_mid", tag="after")

    # Prefill: state starts at 2.0 -> adds 1.0, increments state to 3.0
    r0 = lp_model.forward(prompt, session=session, hooks=prog_s, return_logits=False)
    np.testing.assert_allclose(r0.reads["after"] - r0.reads["before"], 1.0, atol=1e-5)
    np.testing.assert_allclose(session.read_state("counter"), [3.0], atol=1e-6)
    pipelines_after_first = lp_model.cached_pipeline_count()

    # Decode step 0: state is 3.0 -> adds 1.5, increments state to 4.0, no new pipelines compiled
    r1 = lp_model.forward([7], session=session, hooks=prog_s, return_logits=False)
    np.testing.assert_allclose(r1.reads["after"] - r1.reads["before"], 1.5, atol=1e-5)
    np.testing.assert_allclose(session.read_state("counter"), [4.0], atol=1e-6)
    # Decode uses GEMV (new pipeline once) vs prefill GEMM; next decode step must add 0 pipelines
    pipelines_after_decode0 = lp_model.cached_pipeline_count()
    r2 = lp_model.forward([9], session=session, hooks=prog_s, return_logits=False)
    np.testing.assert_allclose(r2.reads["after"] - r2.reads["before"], 2.0, atol=1e-5)
    assert lp_model.cached_pipeline_count() == pipelines_after_decode0
    assert pipelines_after_decode0 >= pipelines_after_first


def test_qwen3_tiny_batch_kv_decode_and_phase_filters() -> None:
    tiny, _ = ensure_fixtures()
    hf_model = AutoModelForCausalLM.from_pretrained(
        tiny, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    lp_model = melatonin.Model.load(str(tiny))

    # 1. Batch size = 2 parity
    batch_ids = [[1, 17, 42, 99, 5], [9, 88, 3, 12, 77]]
    with torch.no_grad():
        hf_logits = hf_model(torch.tensor(batch_ids, dtype=torch.long)).logits.numpy()
    lp_logits = lp_model.forward(batch_ids).logits
    assert lp_logits.shape == hf_logits.shape
    assert float(np.max(np.abs(lp_logits - hf_logits))) < 1e-5

    # 2. KV-cached decode matches full-sequence prefill logits at every step
    full_ids = [1, 17, 42, 99, 5, 128, 7, 33]
    full_logits = lp_model.forward(full_ids).logits
    sess = lp_model.new_session(max_seq=16)
    p_logits = lp_model.forward(full_ids[:5], session=sess).logits
    np.testing.assert_allclose(p_logits, full_logits[:, :5, :], atol=1e-5)
    for t in range(5, len(full_ids)):
        d_logits = lp_model.forward([full_ids[t]], session=sess).logits
        np.testing.assert_allclose(d_logits[:, 0, :], full_logits[:, t, :], atol=1e-5)

    # 3. PhaseFilter ('decode') and PositionSpec::Absolute(('abs', [6])) fire only on pos 6 during decode
    d = lp_model.info["hidden_size"]
    delta = np.ones(d, dtype=np.float32) * 2.0
    prog = melatonin.HookProgram()
    prog.read("blocks.0.resid_mid", tag="before")
    prog.add(
        "blocks.0.resid_mid",
        delta,
        scale=1.0,
        positions=("abs", [6]),
        phase="decode",
    )
    prog.read("blocks.0.resid_mid", tag="after")

    sess.reset()
    r_pre = lp_model.forward(full_ids[:5], session=sess, hooks=prog, return_logits=False)
    np.testing.assert_allclose(r_pre.reads["after"] - r_pre.reads["before"], 0.0, atol=1e-6)
    r_pos5 = lp_model.forward([full_ids[5]], session=sess, hooks=prog, return_logits=False)
    np.testing.assert_allclose(r_pos5.reads["after"] - r_pos5.reads["before"], 0.0, atol=1e-6)
    r_pos6 = lp_model.forward([full_ids[6]], session=sess, hooks=prog, return_logits=False)
    np.testing.assert_allclose(r_pos6.reads["after"] - r_pos6.reads["before"], 2.0, atol=1e-5)
    r_pos7 = lp_model.forward([full_ids[7]], session=sess, hooks=prog, return_logits=False)
    np.testing.assert_allclose(r_pos7.reads["after"] - r_pos7.reads["before"], 0.0, atol=1e-6)


def test_qwen3_06b_parity_hooks_and_greedy() -> None:
    model_dir = qwen3_06b_dir()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    prompt_ids = tok.encode("The capital of France is", add_special_tokens=True)

    # Full 28-layer model: allow slightly higher absolute tolerance for large late-layer residuals
    # while requiring cosine similarity >= 0.999999 everywhere.
    check_all_sites_parity(
        model_dir,
        prompt_ids,
        max_abs_tol=5e-3,
        min_cos_tol=0.999999,
        label="Qwen/Qwen3-0.6B",
    )
    check_hook_interventions(
        model_dir,
        prompt_ids,
        layer_idx=14,
        tol=5e-3,
        label="Qwen/Qwen3-0.6B",
    )
    check_greedy_32(model_dir, prompt_ids, label="Qwen/Qwen3-0.6B")
