"""Live parity suite for MLC q4f32_1 models against drowse.ai's mlc_q4_torch fp32 oracle.

Verifies published `stdlogits/drowse-web-*` checkpoints loaded directly via melatonin's
`MlcDir` loader (`tensor-cache.json` + `mlc-chat-config.json` + `params_shard_*.bin`):
  - Per-layer `resid_post` and final logits on multiple prompts (fp32 relative tol 5e-5,
    cosine >= 0.999999 — observed fp32 FMA reduction-order drift across 24-36 layers is 6e-7..6e-6).
  - Exact 32-token greedy generation match against the fp32 CPU torch oracle.
  - Exact (bit-for-bit) dequantized static weight reads (`embed_rows`, `unembed_rows`,
    `neuron_weights`, `head_weights`).
  - Hooks (`HookProgram`, `PreparedHookProgram`), `lens_read`, and `s_lens_footprint`
    working unchanged on Q4F32 models.

Skips gracefully if a snapshot or `~/Work/drowse.ai/browser-runtime/mlc_q4_torch.py` is
absent (so the public repo stays self-contained when those local artifacts aren't cached).
"""

from __future__ import annotations

import gc
import importlib.util
import os
import pathlib
import sys

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import melatonin  # noqa: E402
from _parity_helpers import cos_sim, find_hf_snapshot  # noqa: E402

ORACLE_PATH = pathlib.Path.home() / "Work" / "drowse.ai" / "browser-runtime" / "mlc_q4_torch.py"

PROMPTS_MULTI = [
    "The capital of France is",
    "In 2026, interpretability on WebGPU runs locally in the browser because",
    "def fibonacci(n):\n    if n <= 1:\n        return n\n    return",
]

# Tight fp32 tolerance: both melatonin and mlc_q4_torch dequantize `(nibble - 7.0) * scale`
# into exact fp32 and accumulate in fp32 with different reduction orders (observed drift: 6e-7..6e-6).
FP32_REL_TOL = 5e-5
FP32_MIN_COS = 0.999999


def _load_oracle_module():
    if not ORACLE_PATH.exists():
        pytest.skip(f"mlc_q4_torch oracle not found at {ORACLE_PATH}")
    spec = importlib.util.spec_from_file_location("mlc_q4_torch", ORACLE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mlc_q4_torch"] = mod
    spec.loader.exec_module(mod)
    return mod


def _require_mlc_snapshot(repo_id: str) -> pathlib.Path:
    snap = find_hf_snapshot(repo_id)
    if snap is None or not (snap / "tensor-cache.json").exists():
        pytest.skip(f"MLC Q4 snapshot {repo_id} not cached locally")
    if not any(snap.glob("params_shard_*.bin")):
        pytest.skip(f"MLC Q4 shards for {repo_id} not downloaded locally")
    return snap


def _oracle_resid_and_logits(
    hf_model: torch.nn.Module, token_ids: list[int]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    captured: dict[str, np.ndarray] = {}
    handles = []
    layers = hf_model.model.layers
    for idx, layer in enumerate(layers):

        def _hook(_mod, _inp, out, layer_idx=idx):
            t = out[0] if isinstance(out, tuple) else out
            captured[f"blocks.{layer_idx}.resid_post"] = t.detach().cpu().float().numpy()

        handles.append(layer.register_forward_hook(_hook))
    try:
        with torch.no_grad():
            out = hf_model(input_ids=torch.tensor([token_ids], dtype=torch.long), use_cache=False)
            logits = out.logits.detach().cpu().float().numpy()
    finally:
        for h in handles:
            h.remove()
    return logits, captured


def _verify_model_parity(
    repo_id: str,
    *,
    add_bos: bool,
    prompts: list[str],
    head_layer: int | None = None,
    check_ops: bool = False,
) -> None:
    oracle = _load_oracle_module()
    snap = _require_mlc_snapshot(repo_id)

    tk = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    m = melatonin.Model.load(str(snap))
    assert m.info["weight_dtype"] == "q4f32", f"expected q4f32, got {m.info['weight_dtype']}"
    num_layers = int(m.info["num_layers"])

    hf_model = oracle.build_transformers_model(snap, device="cpu")

    try:
        # 1. Per-layer resid_post + logits on every prompt
        for p_idx, prompt in enumerate(prompts):
            ids = tk.encode(prompt, add_special_tokens=add_bos)
            hp = melatonin.HookProgram()
            for l in range(num_layers):
                hp.read(f"blocks.{l}.resid_post")
            out = m.forward(ids, hooks=hp)
            lp_logits = np.asarray(out.logits)
            hf_logits, hf_resids = _oracle_resid_and_logits(hf_model, ids)

            worst_rel = 0.0
            worst_layer = -1
            min_cos = 1.0
            for l in range(num_layers):
                key = f"blocks.{l}.resid_post"
                lp_r = np.asarray(out.reads[key])
                hf_r = hf_resids[key]
                assert lp_r.shape == hf_r.shape, f"{repo_id} {key} shape mismatch"
                max_abs = float(np.max(np.abs(lp_r - hf_r)))
                max_mag = float(np.max(np.abs(hf_r))) or 1.0
                rel = max_abs / max_mag
                cs = cos_sim(lp_r, hf_r)
                if rel > worst_rel:
                    worst_rel = rel
                    worst_layer = l
                if cs < min_cos:
                    min_cos = cs
                assert rel < FP32_REL_TOL, (
                    f"{repo_id} prompt {p_idx} {key}: rel={rel:.3e} >= {FP32_REL_TOL}"
                )
                assert cs >= FP32_MIN_COS, (
                    f"{repo_id} prompt {p_idx} {key}: cos={cs:.8f} < {FP32_MIN_COS}"
                )

            l_abs = float(np.max(np.abs(lp_logits - hf_logits)))
            l_mag = float(np.max(np.abs(hf_logits))) or 1.0
            l_rel = l_abs / l_mag
            l_cos = cos_sim(lp_logits, hf_logits)
            print(
                f"[{repo_id}] prompt {p_idx} (T={len(ids)}): "
                f"resid_post worst_rel={worst_rel:.2e} (L{worst_layer}) min_cos={min_cos:.8f} | "
                f"logits rel={l_rel:.2e} abs={l_abs:.2e} cos={l_cos:.8f}"
            )
            assert l_rel < FP32_REL_TOL, f"{repo_id} prompt {p_idx} logits rel={l_rel:.3e}"
            assert l_cos >= FP32_MIN_COS, f"{repo_id} prompt {p_idx} logits cos={l_cos:.8f}"

        # 2. Exact 32-token greedy generation match
        p0_ids = tk.encode(prompts[0], add_special_tokens=add_bos)
        eos = getattr(hf_model.config, "eos_token_id", 0)
        pad_id = int(eos[0]) if isinstance(eos, (list, tuple)) else int(eos or 0)
        with torch.no_grad():
            hf_gen = hf_model.generate(
                torch.tensor([p0_ids], dtype=torch.long),
                max_new_tokens=32,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
            )[0].tolist()
        hf_new = hf_gen[len(p0_ids) :]
        lp_new = list(m.generate_greedy(p0_ids, max_new_tokens=32))
        print(f"[{repo_id}] 32-token greedy exact match: {lp_new == hf_new}")
        assert lp_new == hf_new, f"{repo_id} greedy mismatch:\n  hf={hf_new}\n  lp={lp_new}"

        if check_ops:
            # 3. Static dequantized weight reads (exact bit-for-bit vs oracle weights)
            tok_ids = [0, 1, 7, 42, 1000]
            emb_lp = np.asarray(m.embed_rows(tok_ids))
            emb_hf = (
                hf_model.model.embed_tokens.weight[tok_ids].detach().cpu().float().numpy()
            )
            assert float(np.max(np.abs(emb_lp - emb_hf))) == 0.0

            unemb_lp = np.asarray(m.unembed_rows(tok_ids))
            unemb_hf = hf_model.lm_head.weight[tok_ids].detach().cpu().float().numpy()
            assert float(np.max(np.abs(unemb_lp - unemb_hf))) == 0.0

            n_ids = [0, 3, 17, 127]
            nw = m.neuron_weights(0, n_ids)
            mlp0 = hf_model.model.layers[0].mlp
            gate_hf = mlp0.gate_proj.weight[n_ids].detach().cpu().float().numpy()
            up_hf = mlp0.up_proj.weight[n_ids].detach().cpu().float().numpy()
            down_hf = mlp0.down_proj.weight[:, n_ids].T.detach().cpu().float().numpy()
            assert float(np.max(np.abs(np.asarray(nw["gate"]) - gate_hf))) == 0.0
            assert float(np.max(np.abs(np.asarray(nw["up"]) - up_hf))) == 0.0
            assert float(np.max(np.abs(np.asarray(nw["down"]) - down_hf))) == 0.0

            if head_layer is not None:
                hw = m.head_weights(head_layer, [0, 1])
                attn = hf_model.model.layers[head_layer].self_attn
                q_arr = np.asarray(hw["q"])
                hd = int(q_arr.shape[1])
                # Compare head 0's k, v, o slices exactly (and q slice accounting for gated q_proj)
                k_hf = attn.k_proj.weight[:hd].detach().cpu().float().numpy()
                v_hf = attn.v_proj.weight[:hd].detach().cpu().float().numpy()
                o_hf = attn.o_proj.weight[:, :hd].T.detach().cpu().float().numpy()
                q_hf = attn.q_proj.weight[:hd].detach().cpu().float().numpy()
                assert float(np.max(np.abs(q_arr[0] - q_hf))) == 0.0
                assert float(np.max(np.abs(np.asarray(hw["k"])[0] - k_hf))) == 0.0
                assert float(np.max(np.abs(np.asarray(hw["v"])[0] - v_hf))) == 0.0
                assert float(np.max(np.abs(np.asarray(hw["o"])[0] - o_hf))) == 0.0

            # 4. Hooks + PreparedHookProgram + lens_read on Q4F32 model
            d = int(m.info["hidden_size"])
            steer = np.linspace(-0.05, 0.05, d, dtype=np.float32)
            hp_steer = melatonin.HookProgram()
            hp_steer.add("blocks.0.resid_post", steer, scale=1.0)
            hp_steer.read("blocks.0.resid_post", positions="last")
            hp_steer.read(f"blocks.{num_layers - 1}.resid_post", positions="last")
            prep = m.prepare_hooks(hp_steer)
            out_s = m.forward(p0_ids, hooks=prep, logits="last")
            # Active mask toggles intervention cleanly
            prep.set_active([False, True, True])
            out_off = m.forward(p0_ids, hooks=prep, logits="last")
            delta_r0 = np.asarray(out_s.reads["blocks.0.resid_post"]) - np.asarray(
                out_off.reads["blocks.0.resid_post"]
            )
            assert float(np.max(np.abs(delta_r0.reshape(-1) - steer))) < 1e-5

            # Penultimate lens_read matches final logits top-1 on final resid_post
            last_h = np.asarray(out_off.reads[f"blocks.{num_layers - 1}.resid_post"]).reshape(1, d)
            lens = m.lens_read(last_h, top_k=5)
            top1_logits = int(np.argmax(np.asarray(out_off.logits)[0, -1]))
            assert int(lens["top_ids"][0, 0]) == top1_logits

            # S-lens footprint works on Q4F32 tied/untied embeddings
            mean_e = np.zeros(d, dtype=np.float32)
            var_u = np.array([1.0], dtype=np.float32)
            sl = m.s_lens_footprint(last_h, mean_e=mean_e, var_u=var_u, top_k=5)
            assert sl["top_ids"].shape == (1, 5)
            assert np.all(np.isfinite(sl["top_scores"]))
    finally:
        del hf_model
        del m
        gc.collect()


def test_mlc_q4_qwen3_1_7b_parity():
    _verify_model_parity(
        "stdlogits/drowse-web-qwen3-1.7b",
        add_bos=False,
        prompts=PROMPTS_MULTI,
        head_layer=0,
        check_ops=True,
    )


def test_mlc_q4_gemma3_1b_parity():
    _verify_model_parity(
        "stdlogits/drowse-web-gemma3-1b",
        add_bos=True,
        prompts=PROMPTS_MULTI,
        head_layer=0,
        check_ops=True,
    )


def test_mlc_q4_gemma3_1b_pt_parity():
    _verify_model_parity(
        "stdlogits/drowse-web-gemma3-1b-pt",
        add_bos=True,
        prompts=PROMPTS_MULTI,
        head_layer=0,
        check_ops=True,
    )


def test_mlc_q4_qwen35_2b_base_parity():
    _verify_model_parity(
        "stdlogits/drowse-web-qwen35-2b-base",
        add_bos=False,
        prompts=PROMPTS_MULTI,
        head_layer=3,  # full softmax-attention layer in 3:1 GDN/attn schedule
        check_ops=True,
    )


def test_mlc_q4_gemma3_4b_parity():
    _verify_model_parity(
        "stdlogits/drowse-web-gemma3-4b",
        add_bos=True,
        prompts=[PROMPTS_MULTI[0]],
        head_layer=None,
        check_ops=False,
    )


def test_mlc_q4_qwen3_4b_parity():
    _verify_model_parity(
        "stdlogits/drowse-web-qwen3-4b",
        add_bos=False,
        prompts=[PROMPTS_MULTI[0]],
        head_layer=None,
        check_ops=False,
    )
