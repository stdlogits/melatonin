"""Shared helpers for live HF / neuron-lens parity tests."""

from __future__ import annotations

import json
import os
import pathlib
import sys
from typing import Any

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import melatonin  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "fixtures"
HF_HUB = pathlib.Path.home() / ".cache" / "huggingface" / "hub"


def ensure_fixture(name: str) -> pathlib.Path:
    path = FIXTURES / name
    if not (path / "config.json").exists():
        if str(ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(ROOT / "scripts"))
        import make_fixtures

        make_fixtures.main()
    return path


def find_hf_snapshot(repo_id: str) -> pathlib.Path | None:
    slug = "models--" + repo_id.replace("/", "--")
    snaps = sorted((HF_HUB / slug / "snapshots").glob("*"))
    return snaps[-1] if snaps else None


def resolve_real_checkpoint(repo_id: str, wrapper_fixture: str | None = None) -> pathlib.Path | None:
    snap = find_hf_snapshot(repo_id)
    if snap is not None and (snap / "config.json").exists():
        return snap
    if wrapper_fixture is not None:
        w = ensure_fixture(wrapper_fixture)
        if (w / "config.json").exists() and (w / "model.safetensors").exists():
            return w
    return None


def try_import_neuron_lens():
    try:
        import neuron_lens  # noqa: F401
        from neuron_lens.models import experts
        from neuron_lens.units import ov as ov_neurons
        from neuron_lens.units import qk as qk_neurons

        return ov_neurons, qk_neurons, experts
    except Exception:
        return None


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf, atol=1e-6) else 0.0
    return float(np.dot(af, bf) / denom)


def compare_site_dicts(
    hf_sites: dict[str, np.ndarray],
    lp_sites: dict[str, np.ndarray],
    max_abs_tol: float,
    min_cos_tol: float,
    label: str,
    exact_int_sites: tuple[str, ...] = ("router_indices",),
    rel_tol: float | None = None,
) -> dict[str, tuple[float, float]]:
    report: dict[str, tuple[float, float]] = {}
    failures: list[str] = []

    missing_in_hf = set(lp_sites) - set(hf_sites)
    assert not missing_in_hf, f"{label}: unverified melatonin sites: {sorted(missing_in_hf)}"

    for name in sorted(lp_sites):
        lp = lp_sites[name]
        hf = hf_sites[name]
        assert lp.shape == hf.shape, f"{label} {name}: shape mismatch melatonin={lp.shape} vs hf={hf.shape}"
        if any(tok in name for tok in exact_int_sites):
            exact = bool(np.array_equal(lp.astype(np.int64), hf.astype(np.int64)))
            diff = float(np.max(np.abs(lp.astype(np.int64) - hf.astype(np.int64))))
            report[name] = (diff, 1.0 if exact else 0.0)
            if not exact:
                failures.append(f"{name}: router indices differ (max_diff={diff})")
            continue
        diff = float(np.max(np.abs(lp.astype(np.float64) - hf.astype(np.float64))))
        cs = cos_sim(lp, hf)
        report[name] = (diff, cs)
        max_mag = float(np.max(np.abs(hf.astype(np.float64)))) if hf.size else 1.0
        eff_tol = max(max_abs_tol, rel_tol * max_mag) if rel_tol is not None else max_abs_tol
        if diff > eff_tol or cs < min_cos_tol:
            failures.append(f"{name}: max_abs={diff:.3e} (max_val={max_mag:.2f}) cos={cs:.8f}")

    worst_abs = max(
        (v[0] for k, v in report.items() if not any(tok in k for tok in exact_int_sites)),
        default=0.0,
    )
    worst_cos = min(
        (v[1] for k, v in report.items() if not any(tok in k for tok in exact_int_sites)),
        default=1.0,
    )
    print(
        f"\n[{label}] {len(report)} sites verified: worst_max_abs={worst_abs:.3e}, worst_cos={worst_cos:.8f}"
    )
    for k in sorted(report):
        if k in ("embed.raw", "embed", "norm_final", "logits") or k.startswith("blocks.0.") or k.startswith("blocks.1.") or k.startswith("blocks.2."):
            d, c = report[k]
            print(f"  {k:34s}  max_abs={d:.3e}  cos={c:.8f}")

    assert not failures, f"{label} parity failures:\n" + "\n".join(failures[:25])
    return report


def run_melatonin_all_sites(model: melatonin.Model, token_ids: list[int]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    hooks = melatonin.HookProgram()
    for name in model.site_names():
        hooks.read(name)
    out = model.forward(token_ids, hooks=hooks)
    lp_sites = {name: np.asarray(val) for name, val in out.reads.items()}
    return np.asarray(out.logits), lp_sites


def check_fast_path_parity(
    model: melatonin.Model,
    token_ids: list[int],
    label: str,
    max_abs_tol: float = 1e-4,
) -> None:
    """The fused path against the hooked one: a whole prompt, single steps after a prompt, greedy text."""
    split = len(token_ids) // 2
    seen = {}
    for fast in (False, True):
        model.set_fast_path(fast)
        kernels = model.cached_pipeline_count()
        prompt = np.asarray(model.forward(token_ids).logits)
        session = model.new_session(max(64, len(token_ids) + 16))
        steps = [np.asarray(model.forward(token_ids[:split], session=session).logits)]
        steps += [np.asarray(model.forward([t], session=session).logits) for t in token_ids[split:]]
        text = list(model.generate_greedy(token_ids, 20))
        seen[fast] = prompt, np.concatenate(steps, axis=1), text, model.cached_pipeline_count() - kernels
    model.set_fast_path(False)
    (prompt, steps, text, _), (fast_prompt, fast_steps, fast_text, kernels) = seen[False], seen[True]
    d_prompt = float(np.max(np.abs(prompt - fast_prompt)))
    d_steps = float(np.max(np.abs(steps - fast_steps)))
    print(f"[{label}] fast path vs hooked: prompt={d_prompt:.3e}, steps={d_steps:.3e}, kernels of its own={kernels}")
    assert kernels > 0, f"{label}: the fast path fell back to the hooked one"
    assert d_prompt < max_abs_tol and d_steps < max_abs_tol
    assert text == fast_text, f"{label}: greedy text differs: {text} vs {fast_text}"


def write_q4_twins(
    source: pathlib.Path, out: pathlib.Path, keep: tuple[str, ...] = ()
) -> tuple[pathlib.Path, pathlib.Path]:
    """`source` in 4 bits as a q4f32_1 folder (bilinear maps and matrices named in `keep` stay
    f16), and a folder that holds the very same rounded weights in fp32."""
    from safetensors.torch import load_file, save_file

    config = json.loads((source / "config.json").read_text())
    state = {k: v.float().numpy() for k, v in load_file(source / "model.safetensors").items()}
    if config["model_type"] == "sprout":
        branch = (2.0 / config["num_hidden_layers"]) ** 0.5
        for name in [k for k in state if k.endswith(("o_proj.weight", "down_proj.weight"))]:
            layer = name.split(".")[2]
            scale = "attn_scale" if name.endswith("o_proj.weight") else "mlp_scale"
            state[name] = state[name] * (branch * float(state[f"model.layers.{layer}.{scale}"]))
        state = {k: v for k, v in state.items() if not k.endswith(("attn_scale", "mlp_scale"))}
        config["folded_branch_scales"] = True

    q4, whole = out / "q4", out / "whole"
    records, blob, rounded = [], bytearray(), {}

    def put(name: str, value: np.ndarray, dtype: str) -> None:
        raw = value.tobytes()
        records.append({"name": name, "shape": list(value.shape), "dtype": dtype, "format": "raw",
                        "nbytes": len(raw), "byteOffset": len(blob)})
        blob.extend(raw)

    for name, w in state.items():
        matrix = w.ndim == 2 and name.endswith(("_proj.weight", "attn_gate.weight", "embed_tokens.weight", "lm_head.weight"))
        if not matrix and not name.endswith("qk_bilinear"):
            put(name, w.astype("<f4"), "float32")
            rounded[name] = torch.from_numpy(w.copy())
        elif not matrix or any(part in name for part in keep):
            put(name, w.astype("<f2"), "float16")
            rounded[name] = torch.from_numpy(w.astype(np.float16).astype(np.float32))
        else:
            groups = w.reshape(w.shape[0], -1, 32)
            scale = (np.abs(groups).max(-1) / 7.0).astype("<f2")
            step = np.where(scale == 0, 1, scale).astype(np.float32)[..., None]
            level = np.clip(np.rint(groups / step) + 7, 0, 15).astype("<u4")
            words = (level.reshape(w.shape[0], -1, 8) << (4 * np.arange(8, dtype="<u4"))).sum(-1, dtype="<u4")
            put(name.removesuffix(".weight") + ".q_weight", words, "uint32")
            put(name.removesuffix(".weight") + ".q_scale", scale, "float16")
            rounded[name] = torch.from_numpy(((level.astype(np.float32) - 7) * scale[..., None].astype(np.float32)).reshape(w.shape))

    q4.mkdir(parents=True)
    whole.mkdir()
    (q4 / "params_shard_0.bin").write_bytes(blob)
    shard = {"dataPath": "params_shard_0.bin", "format": "raw-shard", "nbytes": len(blob), "records": records}
    (q4 / "tensor-cache.json").write_text(json.dumps({"metadata": {"ParamSize": len(records)}, "records": [shard]}))
    chat = {"model_type": config["model_type"], "quantization": "q4f32_1", "model_config": config}
    (q4 / "mlc-chat-config.json").write_text(json.dumps(chat))
    (whole / "config.json").write_text(json.dumps(config))
    save_file(rounded, str(whole / "model.safetensors"))
    return q4, whole


def check_q4_parity(source: pathlib.Path, out: pathlib.Path, token_ids: list[int], label: str) -> None:
    """Every site of a 4-bit checkpoint against the same rounded weights in fp32, then its fast path."""
    q4, whole = (melatonin.Model.load(str(p)) for p in write_q4_twins(source, out, keep=("a_proj", "b_proj")))
    want, got = run_melatonin_all_sites(whole, token_ids)[1], run_melatonin_all_sites(q4, token_ids)[1]
    compare_site_dicts(want, got, max_abs_tol=1e-4, min_cos_tol=0.99999, label=f"{label} q4", rel_tol=1e-3)
    check_fast_path_parity(q4, token_ids, f"{label} q4")


def check_kv_or_recurrent_decode_parity(
    model: melatonin.Model,
    token_ids: list[int],
    label: str,
    max_abs_tol: float = 1e-4,
) -> tuple[float, float]:
    """Check full prefill == token-by-token decode == mixed prefill-then-decode."""
    full_logits = np.asarray(model.forward(token_ids).logits)

    # 1. Step-by-step decode from empty session
    max_seq = max(64, len(token_ids) + 16)
    sess = model.new_session(max_seq)
    step_logits = []
    for tok in token_ids:
        step_logits.append(np.asarray(model.forward([tok], session=sess).logits))
    step_cat = np.concatenate(step_logits, axis=1)
    step_diff = float(np.max(np.abs(full_logits - step_cat)))
    assert step_diff < max_abs_tol, f"{label}: step-by-step decode differs from prefill by {step_diff:.3e}"

    # 2. Mixed prefill[:mid] then decode[mid:] one-by-one (and a 2-token chunk if long enough)
    mid = max(1, len(token_ids) // 2)
    sess2 = model.new_session(max_seq)
    parts = [np.asarray(model.forward(token_ids[:mid], session=sess2).logits)]
    rest = token_ids[mid:]
    if len(rest) >= 3:
        parts.append(np.asarray(model.forward(rest[:2], session=sess2).logits))
        for tok in rest[2:]:
            parts.append(np.asarray(model.forward([tok], session=sess2).logits))
    else:
        for tok in rest:
            parts.append(np.asarray(model.forward([tok], session=sess2).logits))
    mixed_cat = np.concatenate(parts, axis=1)
    mixed_diff = float(np.max(np.abs(full_logits - mixed_cat)))
    assert mixed_diff < max_abs_tol, f"{label}: mixed prefill+decode differs from prefill by {mixed_diff:.3e}"
    print(f"[{label}] decode parity: step_diff={step_diff:.3e}, mixed_diff={mixed_diff:.3e}")
    return step_diff, mixed_diff


def check_greedy_parity(
    hf_model: torch.nn.Module,
    lp_model: melatonin.Model,
    prompt_ids: list[int],
    steps: int,
    label: str,
) -> list[int]:
    ids_t = torch.tensor([prompt_ids], dtype=torch.long)
    with torch.no_grad():
        hf_gen = hf_model.generate(
            ids_t,
            max_new_tokens=steps,
            do_sample=False,
            use_cache=True,
            pad_token_id=getattr(hf_model.config, "eos_token_id", 0) or 0,
        )[0].tolist()
    hf_new = hf_gen[len(prompt_ids):]
    lp_new = list(lp_model.generate_greedy(prompt_ids, max_new_tokens=steps))
    print(f"[{label}] greedy {steps} tokens: match={hf_new == lp_new}")
    assert lp_new == hf_new, f"{label} greedy mismatch:\n  hf={hf_new}\n  lp={lp_new}"
    return lp_new


def run_hf_logits(hf_model: torch.nn.Module, token_ids: list[int]) -> np.ndarray:
    with torch.no_grad():
        out = hf_model(input_ids=torch.tensor([token_ids], dtype=torch.long), use_cache=False)
        return out.logits.detach().cpu().float().numpy()
