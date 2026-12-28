"""Phase C2 live parity suite: R-lens, logit-lens, S-lens footprint, SAE encode/decode,
unit activity reducers, attention rows, static weight reads (F32 & packed F16), GPU sampling,
and prepared hook programs against exact PyTorch/HF references."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM

import melatonin
from _parity_helpers import ensure_fixture, try_import_neuron_lens

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def test_lens_read_logit_and_r_lens_parity():
    """Verify logit-lens and R-lens (including Gemma 3 softcap + 1+w RMSNorm) against PyTorch."""
    rng = np.random.default_rng(101)
    for name in ["qwen3_tiny", "gemma3_tiny"]:
        ckpt = FIXTURES / name
        hf = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.float32)
        hf.eval()
        lm = melatonin.Model.load(str(ckpt))
        d = lm.info["hidden_size"]
        v = lm.info["vocab_size"]

        tokens = [1, 7, 13, 29, 42]
        hp = melatonin.HookProgram()
        hp.read("blocks.0.resid_post")
        hp.read(f"blocks.{lm.info['num_layers'] - 1}.resid_post", tag="last_resid")
        out = lm.forward(tokens, hooks=hp)
        h = out.reads["blocks.0.resid_post"][0]  # [T, d]
        last_h = out.reads["last_resid"][0]

        probes = [0, 7, 13, v // 2, v - 1]
        top_k = 16

        # 1. Logit lens on final resid_post must match forward logits softmax
        res_logit = lm.lens_read(last_h, top_k=top_k, probe_token_ids=probes)
        ref_logits = torch.from_numpy(out.logits[0]).to(torch.float64)
        ref_lse = torch.logsumexp(ref_logits, dim=-1).numpy()
        ref_probs = torch.softmax(ref_logits, dim=-1).numpy()
        ref_top_ids = np.argsort(-ref_logits.numpy(), axis=-1, kind="stable")[:, :top_k]
        ref_top_probs = np.take_along_axis(ref_probs, ref_top_ids, axis=-1)
        ref_probe_probs = ref_probs[:, probes]

        assert np.array_equal(res_logit["top_ids"], ref_top_ids)
        lse_err = _max_abs(res_logit["logsumexp"], ref_lse)
        prob_err = _max_abs(res_logit["top_probs"], ref_top_probs)
        probe_err = _max_abs(res_logit["probe_probs"], ref_probe_probs)
        assert lse_err < 1e-4, f"{name} logit-lens lse err {lse_err}"
        assert prob_err < 1e-5, f"{name} logit-lens top_probs err {prob_err}"
        assert probe_err < 1e-5, f"{name} logit-lens probe_probs err {probe_err}"

        # 2. R-lens with random d x d matrix J_l on mid-layer resid_post
        J = (rng.standard_normal((d, d)) * (1.0 / np.sqrt(d))).astype(np.float32)
        res_r = lm.lens_read(h, lens_matrix=J, top_k=top_k, probe_token_ids=probes)

        with torch.no_grad():
            mapped = torch.from_numpy(h) @ torch.from_numpy(J).T
            normed = hf.model.norm(mapped)
            r_logits = hf.lm_head(normed)
            softcap = getattr(hf.config, "final_logit_softcapping", None)
            if softcap is not None:
                r_logits = torch.tanh(r_logits / softcap) * softcap
            r_logits_64 = r_logits.to(torch.float64)
            r_lse = torch.logsumexp(r_logits_64, dim=-1).numpy()
            r_probs = torch.softmax(r_logits_64, dim=-1).numpy()
            r_top_ids = np.argsort(-r_logits_64.numpy(), axis=-1, kind="stable")[:, :top_k]
            r_top_probs = np.take_along_axis(r_probs, r_top_ids, axis=-1)
            r_probe_probs = r_probs[:, probes]

        assert np.array_equal(res_r["top_ids"], r_top_ids)
        r_lse_err = _max_abs(res_r["logsumexp"], r_lse)
        r_prob_err = _max_abs(res_r["top_probs"], r_top_probs)
        r_probe_err = _max_abs(res_r["probe_probs"], r_probe_probs)
        print(
            f"\n[C2 lens_read {name}] logit_lens(lse={lse_err:.2e}, prob={prob_err:.2e}) "
            f"r_lens(lse={r_lse_err:.2e}, prob={r_prob_err:.2e}, probe={r_probe_err:.2e})"
        )
        assert r_lse_err < 1e-4
        assert r_prob_err < 1e-5
        assert r_probe_err < 1e-5


def test_s_lens_footprint_parity():
    """Verify S-lens footprint read (Gemma 3's embed_scale, Olmicro's embed_norm, masking) against PyTorch."""
    rng = np.random.default_rng(202)
    # (neuron_lens registers Olmicro with transformers 5.27.)
    names = ["qwen3_tiny", "gemma3_tiny"]
    if try_import_neuron_lens() and ensure_fixture("olmicro_tiny"):
        names.append("olmicro_tiny")
    for name in names:
        ckpt = FIXTURES / name
        hf = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.float32)
        hf.eval()
        lm = melatonin.Model.load(str(ckpt))
        d = lm.info["hidden_size"]
        v = lm.info["vocab_size"]

        with torch.no_grad():
            E = hf.model.embed_tokens.weight.detach().numpy().astype(np.float64)
            embed_scale = float(np.sqrt(d)) if "gemma3" in name else 1.0
            E_scaled = E * embed_scale
            if "olmicro" in name:
                into_block_0 = []
                handle = hf.model.embed_norm.register_forward_hook(lambda m, i, o: into_block_0.append(o[0]))
                hf(torch.arange(v)[None])
                handle.remove()
                E_scaled = into_block_0[0].numpy().astype(np.float64)

        mean_e = E_scaled.mean(axis=0).astype(np.float32)
        E_centered = E_scaled - mean_e.astype(np.float64)
        cov_e = ((E_centered.T @ E_centered) / v).astype(np.float32)
        neutral_mean = (rng.standard_normal(d) * 0.1).astype(np.float32)
        K = (rng.standard_normal((d, d)) * (1.0 / np.sqrt(d))).astype(np.float32)
        h = (rng.standard_normal((4, d)) * 0.5).astype(np.float32)
        mask_ids = [0, 1, 2, v - 1]
        probes = [3, 17, 64, v - 2]
        top_k = 12

        res = lm.s_lens_footprint(
            h,
            mean_e=mean_e,
            k_matrix=K,
            neutral_mean=neutral_mean,
            cov_e=cov_e,
            mask_ids=mask_ids,
            top_k=top_k,
            probe_token_ids=probes,
        )

        # Exact reference
        u = (h.astype(np.float64) - neutral_mean.astype(np.float64)) @ K.astype(np.float64).T
        dots = u @ E_scaled.T
        u_dot_m = u @ mean_e.astype(np.float64)
        var_u = np.einsum("ri,ij,rj->r", u, cov_e.astype(np.float64), u)
        scores = (dots - u_dot_m[:, None]) / np.sqrt(np.maximum(var_u[:, None], 1e-30))
        scores[:, mask_ids] = -np.inf
        ref_top_ids = np.argsort(-scores, axis=-1, kind="stable")[:, :top_k]
        ref_top_scores = np.take_along_axis(scores, ref_top_ids, axis=-1)
        ref_probe_scores = scores[:, probes]

        assert np.array_equal(res["top_ids"], ref_top_ids)
        top_err = _max_abs(res["top_scores"], ref_top_scores)
        probe_err = _max_abs(res["probe_scores"], ref_probe_scores)
        print(f"\n[C2 s_lens_footprint {name}] top_err={top_err:.2e} probe_err={probe_err:.2e}")
        assert top_err < 1e-4
        assert probe_err < 1e-4


def test_sae_encode_decode_relu_and_jumprelu_parity():
    """Verify ReLU and JumpReLU SAE encode, GPU top-k encode, and decode against PyTorch."""
    ckpt = FIXTURES / "qwen3_tiny"
    lm = melatonin.Model.load(str(ckpt))
    d = lm.info["hidden_size"]
    f = 256
    rng = np.random.default_rng(303)

    hp = melatonin.HookProgram()
    hp.read("blocks.0.resid_post")
    x = lm.forward([1, 5, 9, 17, 25], hooks=hp).reads["blocks.0.resid_post"][0]  # [5, d]

    w_enc = (rng.standard_normal((f, d)) * 0.25).astype(np.float32)
    b_enc = (rng.standard_normal(f) * 0.1).astype(np.float32)
    w_dec = (rng.standard_normal((d, f)) * 0.25).astype(np.float32)
    b_dec = (rng.standard_normal(d) * 0.1).astype(np.float32)
    thresh = np.abs(rng.standard_normal(f) * 0.2).astype(np.float32)
    max_act = (np.abs(rng.standard_normal(f)) + 0.5).astype(np.float32)

    # 1. ReLU SAE with subtract_b_dec=True
    sae_relu = lm.create_sae(w_enc, b_enc, w_dec, b_dec=b_dec, subtract_b_dec=True)
    acts_relu = lm.sae_encode(sae_relu, x)
    topk_relu = lm.sae_encode_topk(sae_relu, x, top_k=16)
    recon_relu = lm.sae_decode(sae_relu, acts_relu)

    ref_acts_relu = np.maximum((x - b_dec) @ w_enc.T + b_enc, 0.0)
    ref_recon_relu = ref_acts_relu @ w_dec.T + b_dec
    ref_topk_ids = np.argsort(-ref_acts_relu, axis=-1, kind="stable")[:, :16]
    ref_topk_vals = np.take_along_axis(ref_acts_relu, ref_topk_ids, axis=-1)

    enc_err = _max_abs(acts_relu, ref_acts_relu)
    dec_err = _max_abs(recon_relu, ref_recon_relu)
    topk_err = _max_abs(topk_relu["acts"], ref_topk_vals)
    assert enc_err < 1e-5
    assert dec_err < 1e-5
    assert topk_err < 1e-5
    # Top non-zero IDs must match exactly (zero-tied indices can differ only where acts==0)
    for r in range(x.shape[0]):
        nz = ref_topk_vals[r] > 1e-6
        assert np.array_equal(topk_relu["ids"][r, nz], ref_topk_ids[r, nz])

    # 2. JumpReLU SAE with threshold + max_act normalization
    sae_jr = lm.create_sae(w_enc, b_enc, w_dec, b_dec=b_dec, threshold=thresh, max_act=max_act)
    acts_jr = lm.sae_encode(sae_jr, x)
    recon_jr = lm.sae_decode(sae_jr, acts_jr)

    pre_jr = x @ w_enc.T + b_enc
    ref_acts_jr = np.where(pre_jr > thresh, pre_jr, 0.0) / max_act
    ref_recon_jr = ref_acts_jr @ w_dec.T + b_dec
    jr_enc_err = _max_abs(acts_jr, ref_acts_jr)
    jr_dec_err = _max_abs(recon_jr, ref_recon_jr)
    print(
        f"\n[C2 SAE] relu(enc={enc_err:.2e}, topk={topk_err:.2e}, dec={dec_err:.2e}) "
        f"jumprelu(enc={jr_enc_err:.2e}, dec={jr_dec_err:.2e})"
    )
    assert jr_enc_err < 1e-5
    assert jr_dec_err < 1e-5


def test_top_units_pole_reducer_parity():
    """Verify per-position +/- pole top-unit reducer against exact NumPy reference."""
    ckpt = FIXTURES / "qwen3_tiny"
    lm = melatonin.Model.load(str(ckpt))
    hp = melatonin.HookProgram()
    hp.read("blocks.0.mlp.act")
    acts = lm.forward([1, 4, 9, 16, 25, 36], hooks=hp).reads["blocks.0.mlp.act"][0]  # [6, I]
    n_units = acts.shape[-1]
    rng = np.random.default_rng(404)
    scale_pos = rng.uniform(0.2, 2.5, size=n_units).astype(np.float32)
    scale_neg = rng.uniform(0.2, 2.5, size=n_units).astype(np.float32)
    top_k = 16

    res = lm.top_units(acts, scale_pos=scale_pos, scale_neg=scale_neg, top_k=top_k)

    pos_sc = acts / scale_pos
    neg_sc = (-acts) / scale_neg
    ref_pos_ids = np.argsort(-pos_sc, axis=-1, kind="stable")[:, :top_k]
    ref_neg_ids = np.argsort(-neg_sc, axis=-1, kind="stable")[:, :top_k]
    ref_pos_sc = np.take_along_axis(pos_sc, ref_pos_ids, axis=-1)
    ref_neg_sc = np.take_along_axis(neg_sc, ref_neg_ids, axis=-1)
    ref_pos_raw = np.take_along_axis(acts, ref_pos_ids, axis=-1)
    ref_neg_raw = np.take_along_axis(acts, ref_neg_ids, axis=-1)

    assert np.array_equal(res["pos_ids"], ref_pos_ids)
    assert np.array_equal(res["neg_ids"], ref_neg_ids)
    p_err = _max_abs(res["pos_scores"], ref_pos_sc)
    n_err = _max_abs(res["neg_scores"], ref_neg_sc)
    pr_err = _max_abs(res["pos_raw"], ref_pos_raw)
    nr_err = _max_abs(res["neg_raw"], ref_neg_raw)
    print(f"\n[C2 top_units] pos_err={p_err:.2e} neg_err={n_err:.2e} raw_err={max(pr_err, nr_err):.2e}")
    assert p_err < 1e-6
    assert n_err < 1e-6
    assert pr_err == 0.0
    assert nr_err == 0.0


def test_attn_rows_parity():
    """Verify attention pattern row extraction (prefill and cached decode) against HF."""
    ckpt = FIXTURES / "qwen3_tiny"
    hf = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.float32, attn_implementation="eager")
    hf.eval()
    lm = melatonin.Model.load(str(ckpt))

    tokens = [2, 8, 15, 22, 31, 44]
    with torch.no_grad():
        hf_out = hf(torch.tensor([tokens]), output_attentions=True)
        hf_pat = hf_out.attentions[1].numpy()  # [1, H, T, T]

    # Prefill subset
    heads = [1, 3]
    positions = [0, 2, 5]
    rows = lm.attn_rows(tokens, layer=1, heads=heads, positions=positions)
    ref = hf_pat[:, heads, :, :][:, :, positions, :]
    err_prefill = _max_abs(rows, ref)
    assert rows.shape == ref.shape
    assert err_prefill < 1e-5

    # Cached decode step for last token
    sess = lm.new_session(max_seq=16)
    lm.forward(tokens[:-1], session=sess, return_logits=False)
    dec_rows = lm.attn_rows([tokens[-1]], layer=1, heads=heads, positions=[0], session=sess)
    ref_dec = hf_pat[:, heads, -1:, :]
    err_dec = _max_abs(dec_rows, ref_dec)
    print(f"\n[C2 attn_rows] prefill_err={err_prefill:.2e} decode_err={err_dec:.2e}")
    assert dec_rows.shape == ref_dec.shape
    assert err_dec < 1e-5


def test_static_weight_reads_parity():
    """Verify embed/unembed/neuron/head static weight reads across architectures (F32 & packed F16)."""
    # 1. Qwen3 (F32 & packed F16)
    ckpt = FIXTURES / "qwen3_tiny"
    hf = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.float32)
    sd = hf.state_dict()
    for wdtype in ["f32", "f16"]:
        lm = melatonin.Model.load(str(ckpt), weight_dtype=wdtype)
        tok_ids = [0, 5, 19, 127]
        n_ids = [0, 7, 31]
        h_ids = [0, 2, 3]

        emb = lm.embed_rows(tok_ids)
        unemb = lm.unembed_rows(tok_ids)
        nw = lm.neuron_weights(0, n_ids)
        hw = lm.head_weights(0, h_ids)

        def ref_t(t: torch.Tensor) -> np.ndarray:
            if wdtype == "f16":
                return t.to(torch.float16).to(torch.float32).numpy()
            return t.numpy()

        ref_e = ref_t(sd["model.embed_tokens.weight"])[tok_ids]
        lm_key = "lm_head.weight" if "lm_head.weight" in sd else "model.embed_tokens.weight"
        ref_u = ref_t(sd[lm_key])[tok_ids]
        ref_g = ref_t(sd["model.layers.0.mlp.gate_proj.weight"])[n_ids]
        ref_up = ref_t(sd["model.layers.0.mlp.up_proj.weight"])[n_ids]
        ref_dn = ref_t(sd["model.layers.0.mlp.down_proj.weight"])[:, n_ids].T

        hd = lm.info["head_dim"]
        groups = lm.info["num_attention_heads"] // lm.info["num_key_value_heads"]
        q_w = ref_t(sd["model.layers.0.self_attn.q_proj.weight"])
        k_w = ref_t(sd["model.layers.0.self_attn.k_proj.weight"])
        v_w = ref_t(sd["model.layers.0.self_attn.v_proj.weight"])
        o_w = ref_t(sd["model.layers.0.self_attn.o_proj.weight"])
        ref_q = np.stack([q_w[h * hd : (h + 1) * hd] for h in h_ids])
        ref_k = np.stack([k_w[(h // groups) * hd : ((h // groups) + 1) * hd] for h in h_ids])
        ref_v = np.stack([v_w[(h // groups) * hd : ((h // groups) + 1) * hd] for h in h_ids])
        ref_o = np.stack([o_w[:, h * hd : (h + 1) * hd].T for h in h_ids])

        assert _max_abs(emb, ref_e) == 0.0
        assert _max_abs(unemb, ref_u) == 0.0
        assert _max_abs(nw["gate"], ref_g) == 0.0
        assert _max_abs(nw["up"], ref_up) == 0.0
        assert _max_abs(nw["down"], ref_dn) == 0.0
        assert _max_abs(hw["q"], ref_q) == 0.0
        assert _max_abs(hw["k"], ref_k) == 0.0
        assert _max_abs(hw["v"], ref_v) == 0.0
        assert _max_abs(hw["o"], ref_o) == 0.0

    # 2. Qwen3.5 gated q_proj (`q_has_gate=True`) at its full-attention layer
    ckpt35 = FIXTURES / "qwen3_5_tiny"
    hf35 = AutoModelForCausalLM.from_pretrained(ckpt35, dtype=torch.float32)
    sd35 = hf35.state_dict()
    lm35 = melatonin.Model.load(str(ckpt35))
    hd35 = lm35.info["head_dim"]
    full_attn_l = hf35.config.layer_types.index("full_attention")
    hw35 = lm35.head_weights(full_attn_l, [0, 2])
    q_full = sd35[f"model.layers.{full_attn_l}.self_attn.q_proj.weight"].numpy()
    # q_proj packs [q(hd), gate(hd)] per head -> stride = 2 * hd
    ref_q35 = np.stack([q_full[h * 2 * hd35 : h * 2 * hd35 + hd35] for h in [0, 2]])
    assert _max_abs(hw35["q"], ref_q35) == 0.0

    # 3. GPT-2 (transposed Conv1D fused QKV + ungated MLP) & Pythia (interleaved fused QKV)
    for name, qkv_key, fc_key, out_key, is_gpt2 in [
        ("real_gpt2", "transformer.h.0.attn.c_attn.weight", "transformer.h.0.mlp.c_fc.weight", "transformer.h.0.mlp.c_proj.weight", True),
        ("real_pythia_70m", "gpt_neox.layers.0.attention.query_key_value.weight", "gpt_neox.layers.0.mlp.dense_h_to_4h.weight", "gpt_neox.layers.0.mlp.dense_4h_to_h.weight", False),
    ]:
        ck = FIXTURES / name
        if not ck.exists():
            continue
        hf_m = AutoModelForCausalLM.from_pretrained(ck, dtype=torch.float32)
        sd_m = hf_m.state_dict()
        lm_m = melatonin.Model.load(str(ck))
        nw_m = lm_m.neuron_weights(0, [1, 5])
        assert nw_m["gate"] is None
        fc_w = sd_m[fc_key].numpy().T if is_gpt2 else sd_m[fc_key].numpy()
        out_w = sd_m[out_key].numpy().T if is_gpt2 else sd_m[out_key].numpy()
        assert _max_abs(nw_m["up"], fc_w[[1, 5]]) == 0.0
        assert _max_abs(nw_m["down"], out_w[:, [1, 5]].T) == 0.0

        hw_m = lm_m.head_weights(0, [0, 1])
        qkv_w = sd_m[qkv_key].numpy().T if is_gpt2 else sd_m[qkv_key].numpy()
        hd_m = lm_m.info["head_dim"]
        nh_m = lm_m.info["num_attention_heads"]
        if is_gpt2:
            span = nh_m * hd_m
            ref_qm = np.stack([qkv_w[h * hd_m : (h + 1) * hd_m] for h in [0, 1]])
            ref_km = np.stack([qkv_w[span + h * hd_m : span + (h + 1) * hd_m] for h in [0, 1]])
            ref_vm = np.stack([qkv_w[2 * span + h * hd_m : 2 * span + (h + 1) * hd_m] for h in [0, 1]])
        else:
            ref_qm = np.stack([qkv_w[h * 3 * hd_m : h * 3 * hd_m + hd_m] for h in [0, 1]])
            ref_km = np.stack([qkv_w[h * 3 * hd_m + hd_m : h * 3 * hd_m + 2 * hd_m] for h in [0, 1]])
            ref_vm = np.stack([qkv_w[h * 3 * hd_m + 2 * hd_m : h * 3 * hd_m + 3 * hd_m] for h in [0, 1]])
        assert _max_abs(hw_m["q"], ref_qm) == 0.0
        assert _max_abs(hw_m["k"], ref_km) == 0.0
        assert _max_abs(hw_m["v"], ref_vm) == 0.0

    # 4. MoE routed + shared expert neurons (`qwen3_moe_tiny`)
    ckpt_moe = FIXTURES / "qwen3_moe_tiny"
    hf_moe = AutoModelForCausalLM.from_pretrained(ckpt_moe, dtype=torch.float32)
    sd_moe = hf_moe.state_dict()
    lm_moe = melatonin.Model.load(str(ckpt_moe))
    gu_w = sd_moe["model.layers.0.mlp.experts.gate_up_proj"].numpy()  # [E, 2*I, D]
    dn_w = sd_moe["model.layers.0.mlp.experts.down_proj"].numpy()  # [E, D, I]
    I = gu_w.shape[1] // 2
    nw_moe = lm_moe.neuron_weights(0, [0, I + 3])
    assert _max_abs(nw_moe["gate"][0], gu_w[0, 0]) == 0.0
    assert _max_abs(nw_moe["up"][0], gu_w[0, I]) == 0.0
    assert _max_abs(nw_moe["down"][0], dn_w[0, :, 0]) == 0.0
    assert _max_abs(nw_moe["gate"][1], gu_w[1, 3]) == 0.0
    assert _max_abs(nw_moe["up"][1], gu_w[1, I + 3]) == 0.0
    assert _max_abs(nw_moe["down"][1], dn_w[1, :, 3]) == 0.0
    print("\n[C2 static_weight_reads] bit-exact (0.0) across qwen3(f32+f16), qwen3_5, gpt2, pythia, qwen3_moe")


def test_neuron_write_dots_parity():
    """`neuron_write_dots` against HF's down projections and against `neuron_weights`: dense
    f32 and packed f16 (qwen3), routed and shared MoE neurons (qwen3_5_moe)."""
    rng = np.random.default_rng(0)

    ckpt = FIXTURES / "qwen3_tiny"
    hf = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.float32)
    sd = hf.state_dict()
    for wdtype in ["f32", "f16"]:
        lm = melatonin.Model.load(str(ckpt), weight_dtype=wdtype)
        d = lm.info["hidden_size"]
        n_ids = [31, 0, 7, 7, 16]
        vectors = rng.standard_normal((3, d)).astype(np.float32)
        dots = lm.neuron_write_dots(0, vectors, n_ids)
        assert dots.shape == (3, len(n_ids))
        down = sd["model.layers.0.mlp.down_proj.weight"]
        if wdtype == "f16":
            down = down.to(torch.float16).to(torch.float32)
        ref = vectors.astype(np.float64) @ down.numpy().astype(np.float64)[:, n_ids]
        assert _max_abs(dots, ref) < 1e-5 * max(1.0, np.abs(ref).max())
        via_weights = vectors.astype(np.float64) @ lm.neuron_weights(0, n_ids)["down"].T.astype(np.float64)
        assert _max_abs(dots, via_weights) < 1e-5 * max(1.0, np.abs(ref).max())

    # Routed neuron `e·I + i` is column `i` of expert `e`'s down projection; the shared expert's
    # neurons follow the routed ones.
    ckpt_moe = FIXTURES / "qwen3_5_moe_tiny"
    lm_moe = melatonin.Model.load(str(ckpt_moe))
    d = lm_moe.info["hidden_size"]
    with safe_open(str(ckpt_moe / "model.safetensors"), "np") as f:
        p = "model.layers.0.mlp"
        routed = [f.get_tensor(f"{p}.experts.{e}.down_proj.weight") for e in range(6)]
        shared = f.get_tensor(f"{p}.shared_expert.down_proj.weight")
    columns = np.concatenate([*routed, shared], axis=1).astype(np.float64)  # [D, 6·32 + 48]
    total = columns.shape[1]
    n_ids = [0, 31, 32, 5 * 32 + 3, total - 48, total - 1, 40]
    vectors = rng.standard_normal((2, d)).astype(np.float32)
    dots = lm_moe.neuron_write_dots(0, vectors, n_ids)
    ref = vectors.astype(np.float64) @ columns[:, n_ids]
    assert _max_abs(dots, ref) < 1e-5 * max(1.0, np.abs(ref).max())
    via_weights = vectors.astype(np.float64) @ lm_moe.neuron_weights(0, n_ids)["down"].T.astype(np.float64)
    assert _max_abs(dots, via_weights) < 1e-5 * max(1.0, np.abs(ref).max())
    with pytest.raises(Exception):
        lm_moe.neuron_write_dots(0, vectors, [total])
    print("\n[C2 neuron_write_dots] qwen3 f32/f16 and qwen3_5_moe routed+shared vs HF and neuron_weights")



def test_head_write_dots_and_lens_transport_parity():
    """`head_write_dots` against HF's o_proj columns and `head_weights` (qwen3 f32/f16, gemma3's
    `Decoder`), and `lens_transport` against numpy in both orientations, with identity blocks
    and planes of a stacked lens matrix."""
    rng = np.random.default_rng(1)
    for name, wdtypes in [("qwen3_tiny", ["f32", "f16"]), ("gemma3_tiny", ["f32"])]:
        ckpt = FIXTURES / name
        hf = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.float32)
        sd = {k.removeprefix("model.language_model.").removeprefix("model."): v for k, v in hf.state_dict().items()}
        for wdtype in wdtypes:
            lm = melatonin.Model.load(str(ckpt), weight_dtype=wdtype)
            d = lm.info["hidden_size"]
            hd = lm.info["head_dim"]
            heads = [1, 0, 1]
            cols = [h * hd + c for h in heads for c in range(hd)]
            vectors = rng.standard_normal((3, d)).astype(np.float32)
            dots = lm.head_write_dots(0, vectors, heads)
            assert dots.shape == (3, len(cols))
            o = sd["layers.0.self_attn.o_proj.weight"]
            if wdtype == "f16":
                o = o.to(torch.float16).to(torch.float32)
            ref = vectors.astype(np.float64) @ o.numpy().astype(np.float64)[:, cols]
            assert _max_abs(dots, ref) < 1e-5 * max(1.0, np.abs(ref).max())
            via_weights = vectors.astype(np.float64) @ lm.head_weights(0, heads)["o"].reshape(-1, d).T.astype(np.float64)
            assert _max_abs(dots, via_weights) < 1e-5 * max(1.0, np.abs(ref).max())
            with pytest.raises(Exception):
                lm.head_write_dots(0, vectors, [lm.info["num_attention_heads"]])

    lm = melatonin.Model.load(str(FIXTURES / "qwen3_tiny"))
    d = lm.info["hidden_size"]
    planes = rng.standard_normal((2, d, d)).astype(np.float32) * 0.1
    stacked = lm.create_lens_matrix(planes)
    rows = rng.standard_normal((3, 2, d)).astype(np.float32)
    for transpose in [False, True]:
        got = lm.lens_transport(rows, [stacked, None, stacked], transpose, lens_layers=[1, 0, 0])
        assert got.shape == rows.shape
        mats = [planes[1], np.eye(d, dtype=np.float32), planes[0]]
        ref = np.stack([rows[b].astype(np.float64) @ (mats[b].T if transpose else mats[b]).astype(np.float64) for b in range(3)])
        assert _max_abs(got, ref) < 1e-5 * max(1.0, np.abs(ref).max())
    with pytest.raises(Exception):
        lm.lens_transport(rows, [stacked], False, lens_layers=[2])
    print("\n[C2 head_write_dots, lens_transport] qwen3 f32/f16 and gemma3 vs HF and head_weights; transport vs numpy")

def test_gpu_sampling_parity():
    """Verify GPU sampling (greedy, temperature, top-k, top-p, entropy, logprob, alternatives)."""
    ckpt = FIXTURES / "qwen3_tiny"
    lm = melatonin.Model.load(str(ckpt))
    tokens = [1, 11, 22, 33]

    out = lm.forward(tokens)
    last_logits = torch.from_numpy(out.logits[0, -1]).to(torch.float64)

    # 1. Greedy (temperature=0.0)
    s_greedy = lm.sample_next(tokens, temperature=0.0, return_top_k=12)
    lsm = torch.log_softmax(last_logits, dim=-1)
    probs = torch.softmax(last_logits, dim=-1)
    ref_ent = float(-(probs * lsm).sum().item())
    ref_top_ids = torch.argsort(last_logits, descending=True, stable=True)[:12].tolist()
    ref_top_probs = probs[ref_top_ids].numpy()

    assert s_greedy["token_id"] == ref_top_ids[0]
    assert s_greedy["top_ids"] == ref_top_ids
    ent_err = abs(s_greedy["entropy"] - ref_ent)
    lp_err = abs(s_greedy["logprob"] - float(lsm[ref_top_ids[0]].item()))
    tp_err = _max_abs(np.array(s_greedy["top_probs"]), ref_top_probs)
    assert ent_err < 1e-4
    assert lp_err < 1e-5
    assert tp_err < 1e-5

    # 2. Temperature + top-k + top-p sampling
    temp = 0.75
    top_k = 24
    top_p = 0.85
    scaled = last_logits / temp
    lsm_t = torch.log_softmax(scaled, dim=-1)
    probs_t = torch.softmax(scaled, dim=-1)
    ref_ent_t = float(-(probs_t * lsm_t).sum().item())

    # Compute exact nucleus support
    sorted_ids = torch.argsort(scaled, descending=True, stable=True)[:top_k].tolist()
    p_sub = probs_t[sorted_ids].numpy()
    p_sub = p_sub / p_sub.sum()
    cum = np.cumsum(p_sub)
    keep = int(np.searchsorted(cum, top_p) + 1)
    keep = min(max(keep, 1), top_k)
    nucleus = set(sorted_ids[:keep])

    draws = set()
    for seed in range(20):
        s1 = lm.sample_next(tokens, temperature=temp, top_k=top_k, top_p=top_p, seed=seed, return_top_k=8)
        s2 = lm.sample_next(tokens, temperature=temp, top_k=top_k, top_p=top_p, seed=seed, return_top_k=8)
        assert s1["token_id"] == s2["token_id"], "deterministic seed failed"
        assert s1["token_id"] in nucleus, f"sampled {s1['token_id']} outside top-k/top-p nucleus"
        assert abs(s1["entropy"] - ref_ent_t) < 1e-4
        assert abs(s1["logprob"] - float(lsm_t[s1["token_id"]].item())) < 1e-5
        draws.add(s1["token_id"])
    assert len(draws) > 1, "sampling across 20 seeds collapsed to a single token"
    print(
        f"\n[C2 sample_next] greedy(ent_err={ent_err:.2e}, lp_err={lp_err:.2e}, top_prob_err={tp_err:.2e}) "
        f"nucleus(size={len(nucleus)}, unique_draws={len(draws)}/20)"
    )


def test_prepared_hook_program_decode_parity():
    """Verify PreparedHookProgram runs with 0 payload uploads per decode step and bit-exact parity."""
    ckpt = FIXTURES / "qwen3_tiny"
    lm = melatonin.Model.load(str(ckpt))
    d = lm.info["hidden_size"]
    rng = np.random.default_rng(505)

    vec = rng.standard_normal(d).astype(np.float32) * 0.2
    r_rows = rng.standard_normal((2, d)).astype(np.float32) * 0.1
    w_rows = rng.standard_normal((2, d)).astype(np.float32) * 0.1
    custom_src = """
struct HookCtx {
    batch: u32, seq_len: u32, dim: u32, pos_offset: u32,
    phase: u32, step: u32, pos_start: u32, pos_end: u32,
};
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<uniform> ctx: HookCtx;
@group(0) @binding(2) var<storage, read> params: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = ctx.batch * ctx.seq_len * ctx.dim;
    if (idx >= total) { return; }
    let d_idx = idx % ctx.dim;
    x[idx] = x[idx] + params[0] * state[d_idx];
}
"""
    hp = melatonin.HookProgram()
    hp.add("blocks.0.resid_mid", vec, scale=0.5, positions="last")
    hp.project_out("blocks.0.resid_post", r_rows, w_rows, scale=0.8, positions="all")
    hp.set_units("blocks.1.mlp.act", [2, 9, 15], [0.0, 1.25, -0.5], positions="all")
    hp.custom_wgsl("blocks.1.resid_post", custom_src, params=[0.3], state_slot="steer")
    hp.read_units("blocks.1.mlp.act", [0, 2, 9, 15], tag="u_act", positions="last")

    prepared = lm.prepare_hooks(hp)
    assert prepared.num_preloaded_buffers >= 7

    sess_raw = lm.new_session(max_seq=32)
    sess_prep = lm.new_session(max_seq=32)
    state_vec = rng.standard_normal(d).astype(np.float32) * 0.1
    sess_raw.set_state("steer", state_vec)
    sess_prep.set_state("steer", state_vec)

    prompt = [1, 7, 13, 19]
    out_raw = lm.forward(prompt, session=sess_raw, hooks=hp)
    out_prep, _ = lm.forward_prepared(prompt, prepared=prepared, session=sess_prep)
    assert _max_abs(out_raw.logits, out_prep.logits) == 0.0
    assert _max_abs(out_raw.reads["u_act"], out_prep.reads["u_act"]) == 0.0

    tok = int(np.argmax(out_raw.logits[0, -1]))
    for step in range(8):
        o_r = lm.forward([tok], session=sess_raw, hooks=hp)
        o_p, uploads = lm.forward_prepared([tok], prepared=prepared, session=sess_prep)
        assert uploads == 0, f"decode step {step} had {uploads} payload uploads (expected 0)"
        assert _max_abs(o_r.logits, o_p.logits) == 0.0
        assert _max_abs(o_r.reads["u_act"], o_p.reads["u_act"]) == 0.0
        tok = int(np.argmax(o_r.logits[0, -1]))
    print("\n[C2 prepared_hooks] 8/8 decode steps: 0 payload uploads, 0.0 max_abs diff")


def test_wire_format_v1_and_active_mask_parity():
    """Verify shared wire format v1 round-trip, strict version validation, and PreparedHookProgram active mask."""
    import json

    assert melatonin.HOOK_PROGRAM_WIRE_VERSION == 1
    ckpt = FIXTURES / "qwen3_tiny"
    lm = melatonin.Model.load(str(ckpt))
    d = lm.info["hidden_size"]
    rng = np.random.default_rng(606)
    vec0 = rng.standard_normal(d).astype(np.float32) * 0.25
    vec1 = rng.standard_normal(d).astype(np.float32) * 0.25
    tokens = [2, 9, 17, 31]

    # Build via HookProgram, serialize to wire v1, reconstruct via from_wire and prepare_hooks_from_wire
    hp = melatonin.HookProgram()
    hp.add("blocks.0.resid_mid", vec0, scale=0.75)
    hp.add("blocks.1.resid_post", vec1, scale=-0.5)
    hp.read("blocks.1.resid_post", tag="post")
    wire_json, wire_bufs = hp.to_wire()
    parsed = json.loads(wire_json)
    assert parsed["format"] == 1
    assert len(parsed["actions"]) == 3
    assert len(wire_bufs) == 2

    hp_rt = melatonin.HookProgram.from_wire(wire_json, wire_bufs)
    assert len(hp_rt) == 3
    prep = lm.prepare_hooks_from_wire(wire_json, wire_bufs)
    assert prep.num_actions == 3
    assert prep.active == [True, True, True]

    # Strict validation: unknown version, missing format, unknown field
    with pytest.raises(RuntimeError, match="unsupported hook program wire format version"):
        lm.prepare_hooks_from_wire(json.dumps({"format": 2, "actions": []}), [])
    with pytest.raises(RuntimeError):
        melatonin.HookProgram.from_wire(json.dumps({"actions": []}), [])
    with pytest.raises(RuntimeError):
        lm.prepare_hooks_from_wire(json.dumps({"format": 1, "actions": [], "unexpected": 1}), [])
    with pytest.raises(RuntimeError):
        prep.set_active([True, False])  # wrong length

    # Baseline unhooked vs all-inactive prepared
    base_out = lm.forward(tokens)
    prep.set_all_active(False)
    assert prep.active == [False, False, False]
    off_out, _ = lm.forward_prepared(tokens, prepared=prep)
    assert off_out.reads == {}
    assert _max_abs(base_out.logits, off_out.logits) == 0.0

    # Enable only action 0 + read action 2 -> matches single-add program bit-for-bit
    prep.set_active([True, False, True])
    hp_only0 = melatonin.HookProgram()
    hp_only0.add("blocks.0.resid_mid", vec0, scale=0.75)
    hp_only0.read("blocks.1.resid_post", tag="post")
    ref0 = lm.forward(tokens, hooks=hp_only0)
    got0, _ = lm.forward_prepared(tokens, prepared=prep)
    assert _max_abs(got0.logits, ref0.logits) == 0.0
    assert _max_abs(got0.reads["post"], ref0.reads["post"]) == 0.0

    # Decode step toggling active mask dynamically with 0 payload uploads
    sess_p = lm.new_session(max_seq=32)
    sess_r = lm.new_session(max_seq=32)
    lm.forward(tokens, session=sess_p)
    lm.forward(tokens, session=sess_r)
    prep.set_action_active(1, True)
    assert prep.active == [True, True, True]
    o_p, uploads = lm.forward_prepared([5], prepared=prep, session=sess_p)
    o_r = lm.forward([5], hooks=hp_rt, session=sess_r)
    assert uploads == 0
    assert _max_abs(o_p.logits, o_r.logits) == 0.0
    print("\n[wire v1 + active mask] exact parity (0.0 diff) and 0 decode uploads")


def test_scale_shift_units_live_hf_parity():
    """Verify ScaleShiftUnits via shared wire format against live HF PyTorch hooks on mlp.act, attn.z, and MoE expert_norm."""
    import json

    # 1. qwen3_tiny: mlp.act (unit_width=1) and attn.z (unit_width=head_dim)
    ckpt = FIXTURES / "qwen3_tiny"
    hf = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.float32)
    hf.eval()
    lm = melatonin.Model.load(str(ckpt))
    hd = lm.info["head_dim"]
    tokens = [3, 11, 21, 37, 48]

    mlp_idx = [1, 7, 19, 42]
    mlp_scale = np.array([0.25, 0.0, -1.5, 0.8], dtype=np.float32)
    mlp_shift = np.array([0.4, -0.3, 0.2, 0.5], dtype=np.float32)

    head_idx = [1, 3]
    head_scale = np.array([0.5, 0.2], dtype=np.float32)
    head_shift = np.linspace(-0.2, 0.3, len(head_idx) * hd, dtype=np.float32)

    # Emit raw wire v1 JSON directly (as an external generator like drowse-core would)
    wire = {
        "format": 1,
        "actions": [
            {
                "op": "scale_shift_units",
                "site": "blocks.0.mlp.act",
                "indices": mlp_idx,
                "scale_buf_idx": 0,
                "shift_buf_idx": 1,
                "unit_width": 1,
                "positions": {"kind": "indices", "indices": [0, 2, 4]},
                "phase": {"kind": "any"},
            },
            {
                "op": "scale_shift_units",
                "site": "blocks.1.attn.z",
                "indices": head_idx,
                "scale_buf_idx": 2,
                "shift_buf_idx": 3,
                "unit_width": hd,
                "positions": {"kind": "all"},
                "phase": {"kind": "any"},
            },
        ],
    }
    prep = lm.prepare_hooks_from_wire(
        json.dumps(wire), [mlp_scale, mlp_shift, head_scale, head_shift]
    )
    out_m, _ = lm.forward_prepared(tokens, prepared=prep)

    handles = []

    def mlp_pre_hook(_mod, args):
        x = args[0].clone()
        for p in [0, 2, 4]:
            for k, u in enumerate(mlp_idx):
                x[:, p, u] = x[:, p, u] * float(mlp_scale[k]) + float(mlp_shift[k])
        return (x,) + args[1:]

    def attn_o_pre_hook(_mod, args):
        x = args[0].clone()
        for k, h in enumerate(head_idx):
            sl = slice(h * hd, (h + 1) * hd)
            sh = torch.from_numpy(head_shift[k * hd : (k + 1) * hd])
            x[:, :, sl] = x[:, :, sl] * float(head_scale[k]) + sh
        return (x,) + args[1:]

    handles.append(hf.model.layers[0].mlp.down_proj.register_forward_pre_hook(mlp_pre_hook))
    handles.append(hf.model.layers[1].self_attn.o_proj.register_forward_pre_hook(attn_o_pre_hook))
    try:
        with torch.no_grad():
            hf_logits = hf(torch.tensor([tokens])).logits.numpy()
    finally:
        for h in handles:
            h.remove()

    err = _max_abs(out_m.logits, hf_logits)
    assert err < 1e-4, f"qwen3_tiny scale_shift_units logits err={err}"

    # 2. qwen3_moe_tiny: mlp.expert_norm via ScaleShiftUnits
    ckpt_moe = FIXTURES / "qwen3_moe_tiny"
    lm_moe = melatonin.Model.load(str(ckpt_moe))
    hp_read = melatonin.HookProgram()
    hp_read.read("blocks.0.mlp.expert_norm", tag="norm_before")
    base_moe = lm_moe.forward(tokens, hooks=hp_read)
    norms_before = base_moe.reads["norm_before"]  # [1, T, E]
    n_experts = norms_before.shape[-1]
    e_idx = list(range(n_experts))
    e_scale = np.full(n_experts, 0.5, dtype=np.float32)
    e_shift = np.full(n_experts, 0.1, dtype=np.float32)

    hp_moe = melatonin.HookProgram()
    hp_moe.scale_shift_units("blocks.0.mlp.expert_norm", e_idx, e_scale, e_shift)
    hp_moe.read("blocks.0.mlp.expert_norm", tag="norm_after")
    wire_moe_json, wire_moe_bufs = hp_moe.to_wire()
    prep_moe = lm_moe.prepare_hooks_from_wire(wire_moe_json, wire_moe_bufs)
    out_moe, _ = lm_moe.forward_prepared(tokens, prepared=prep_moe)
    expected_norms = norms_before * 0.5 + 0.1
    norm_err = _max_abs(out_moe.reads["norm_after"], expected_norms)
    assert norm_err < 1e-5
    assert _max_abs(out_moe.logits, base_moe.logits) > 1e-3
    print(f"\n[scale_shift_units] qwen3_tiny hf_err={err:.2e}, qwen3_moe expert_norm_err={norm_err:.2e}")


def test_custom_wgsl_per_row_small_dim_and_session_state_wire_parity():
    """Verify CustomWorkgroups::PerRow at d < 256, @binding(4) positions, and Session.reset / in-place state ops."""
    import json

    ckpt = FIXTURES / "qwen3_tiny"
    hf = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.float32)
    hf.eval()
    lm = melatonin.Model.load(str(ckpt))
    d = lm.info["hidden_size"]
    assert d < 256, "test relies on d < 256 to exercise PerRow workgroup dispatch"

    tokens = [1, 5, 13, 21, 34, 55]
    selected_pos = [0, 2, 5]
    rng = np.random.default_rng(707)
    foot = rng.standard_normal(d).astype(np.float32) * 0.3
    alpha = 0.75

    per_row_wgsl = """
struct HookContext {
    batch: u32, seq_len: u32, dim: u32, pos_offset: u32,
    phase: u32, step: u32, pos_start: u32, pos_end: u32,
    n_pos: u32, n_rows: u32, grid_x: u32, _pad: u32,
};
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<uniform> ctx: HookContext;
@group(0) @binding(2) var<storage, read> params: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;
@group(0) @binding(4) var<storage, read> positions: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * ctx.grid_x + wg.x;
    if (row >= ctx.n_rows) { return; }
    let b = row / ctx.n_pos;
    let p = positions[row % ctx.n_pos];
    let base = (b * ctx.seq_len + p) * ctx.dim;
    var j = lid.x;
    while (j < ctx.dim) {
        x[base + j] = x[base + j] + params[0] * state[j];
        j += 64u;
    }
}
"""
    wire = {
        "format": 1,
        "actions": [
            {
                "op": "custom_wgsl",
                "site": "blocks.0.resid_post",
                "source": per_row_wgsl,
                "entry_point": "main",
                "params_buf_idx": 0,
                "state_slot": "foot",
                "workgroups": {"kind": "per_row"},
                "positions": {"kind": "indices", "indices": selected_pos},
                "phase": {"kind": "any"},
            }
        ],
    }
    prep = lm.prepare_hooks_from_wire(json.dumps(wire), [np.array([alpha], dtype=np.float32)])

    sess = lm.new_session(max_seq=32)
    sess.create_state_zeros("foot", d)
    assert sess.has_state("foot")
    sess.write_state("foot", foot)
    assert _max_abs(sess.read_state("foot"), foot) == 0.0

    out_m, _ = lm.forward_prepared(tokens, prepared=prep, session=sess)

    # Live HF reference: add alpha * foot only on selected_pos [0, 2, 5] at layer 0 output
    def layer0_post_hook(_mod, _args, output):
        if isinstance(output, tuple):
            h = output[0].clone()
            for p in selected_pos:
                h[:, p, :] = h[:, p, :] + alpha * torch.from_numpy(foot)
            return (h,) + output[1:]
        h = output.clone()
        for p in selected_pos:
            h[:, p, :] = h[:, p, :] + alpha * torch.from_numpy(foot)
        return h

    handle = hf.model.layers[0].register_forward_hook(layer0_post_hook)
    try:
        with torch.no_grad():
            hf_logits = hf(torch.tensor([tokens])).logits.numpy()
    finally:
        handle.remove()

    err = _max_abs(out_m.logits, hf_logits)
    assert err < 1e-4, f"per_row custom_wgsl logits err={err}"

    # In-place zero_state + zero_all_state + Session.reset clearing StateBank
    sess.zero_state("foot")
    assert _max_abs(sess.read_state("foot"), np.zeros(d, dtype=np.float32)) == 0.0
    sess.write_state("foot", foot)
    sess.zero_all_state()
    assert _max_abs(sess.read_state("foot"), np.zeros(d, dtype=np.float32)) == 0.0

    sess.reset()
    assert sess.pos == 0 and sess.step == 0
    assert not sess.has_state("foot")
    with pytest.raises(ValueError):
        sess.read_state("foot")
    print(f"\n[per_row custom_wgsl + session state] d={d}<256 hf_err={err:.2e}, reset clears StateBank")


def test_v03_declared_state_slots_survive_reset():
    """Verify declared wire v1 state_slots auto-allocate, survive Session.reset (zeroed in place), and drop on clear_state."""
    import json

    ckpt = FIXTURES / "qwen3_tiny"
    lm = melatonin.Model.load(str(ckpt))
    tokens = [2, 8, 15, 29]

    wgsl = """
struct HookContext {
    batch: u32, seq_len: u32, dim: u32, pos_offset: u32,
    phase: u32, step: u32, pos_start: u32, pos_end: u32,
    n_pos: u32, n_rows: u32, grid_x: u32, flags: u32,
};
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<uniform> ctx: HookContext;
@group(0) @binding(2) var<storage, read> params: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;
@group(0) @binding(4) var<storage, read> positions: array<u32>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.y * ctx.grid_x + wg.x;
    if (row >= ctx.n_rows) { return; }
    let b = row / ctx.n_pos;
    let p = positions[row % ctx.n_pos];
    let base = (b * ctx.seq_len + p) * ctx.dim;
    let bump = params[0] * (state[0] + 1.0);
    var j = lid.x;
    while (j < ctx.dim) {
        x[base + j] = x[base + j] + bump;
        j += 64u;
    }
    if (row == ctx.n_rows - 1u && lid.x == 0u) {
        state[0] = state[0] + 1.0;
        state[1] = select(0.0, 1.0, (ctx.flags & 1u) != 0u);
    }
}
"""
    wire = {
        "format": 1,
        "state_slots": {"counter": 4},
        "actions": [
            {
                "op": "custom_wgsl",
                "site": "blocks.0.resid_post",
                "source": wgsl,
                "entry_point": "main",
                "params_buf_idx": 0,
                "state_slot": "counter",
                "workgroups": {"kind": "per_row"},
                "positions": {"kind": "all"},
                "phase": {"kind": "any"},
            }
        ],
    }
    prep = lm.prepare_hooks_from_wire(json.dumps(wire), [np.array([0.05], dtype=np.float32)])
    assert prep.state_slots == {"counter": 4}

    sess = lm.new_session(max_seq=32)
    # Ad-hoc slot should drop on reset; declared slot auto-allocates on first forward without create_state_zeros!
    sess.create_state_zeros("adhoc", 2)
    out1, _ = lm.forward_prepared(tokens, prepared=prep, session=sess)
    assert sess.has_state("counter")
    st1 = sess.read_state("counter")
    assert st1[0] == 1.0 and st1[1] == 1.0  # cold prefill flag set!

    # Decode step continues sequence -> warm (cold flag == 0) and state[0] increments to 2.0
    lm.forward_prepared([7], prepared=prep, session=sess)
    st2 = sess.read_state("counter")
    assert st2[0] == 2.0 and st2[1] == 0.0

    # Session.reset zeroes declared slot in place and drops ad-hoc slot; no re-creation needed!
    sess.reset()
    assert not sess.has_state("adhoc")
    assert sess.has_state("counter")
    assert _max_abs(sess.read_state("counter"), np.zeros(4, dtype=np.float32)) == 0.0

    # Re-running reused PreparedHookProgram matches the first prefill bit-for-bit!
    out2, _ = lm.forward_prepared(tokens, prepared=prep, session=sess)
    assert _max_abs(out1.logits, out2.logits) == 0.0
    assert sess.read_state("counter")[0] == 1.0

    # Explicit clear_state drops declared slots too
    sess.clear_state()
    assert not sess.has_state("counter")
    print("\n[v0.3 declared state_slots] auto-allocated, survived reset zeroed in place, dropped on clear_state")


def test_v03_custom_wgsl_uniforms_cold_hint_and_standalone_runner():
    """Verify melatonin.run_custom_wgsl without a model: uniform barrier loop, cold flag, odd d, >65535 rows."""
    assert melatonin.HOOK_FLAG_COLD == 1

    wgsl = """
struct HookContext {
    batch: u32, seq_len: u32, dim: u32, pos_offset: u32,
    phase: u32, step: u32, pos_start: u32, pos_end: u32,
    n_pos: u32, n_rows: u32, grid_x: u32, flags: u32,
    u0: u32, u1: u32, u2: u32, u3: u32,
    u4: u32, u5: u32, u6: u32, u7: u32,
};
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<uniform> ctx: HookContext;
@group(0) @binding(2) var<storage, read> params: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;
@group(0) @binding(4) var<storage, read> positions: array<u32>;

var<workgroup> sh: array<f32, 32>;

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.y * ctx.grid_x + wg.x;
    if (row >= ctx.n_rows) { return; }
    let b = row / ctx.n_pos;
    let p = positions[row % ctx.n_pos];
    let base = (b * ctx.seq_len + p) * ctx.dim;

    var acc: f32 = 0.0;
    for (var tile: u32 = 0u; tile < ctx.u0; tile = tile + 1u) {
        sh[lid.x] = f32(tile + 1u) * params[0];
        workgroupBarrier();
        acc = acc + sh[(lid.x + 1u) & 31u];
        workgroupBarrier();
    }
    var j = lid.x;
    while (j < ctx.dim) {
        x[base + j] = x[base + j] + acc + f32(p) * f32(ctx.u1);
        j += 32u;
    }
    if (row == ctx.n_rows - 1u && lid.x == 0u) {
        state[0] = select(0.0, 1.0, (ctx.flags & 1u) != 0u);
        state[1] = f32(ctx.u0);
    }
}
"""
    # 1. Odd small dim (d = 17 < 256), non-contiguous positions, cold vs warm
    x = np.arange(19 * 17, dtype=np.float32).reshape(19, 17) * 0.01
    out_cold, st_cold = melatonin.run_custom_wgsl(
        wgsl,
        x,
        params=[0.5],
        uniforms=[6, 2],  # acc = (1+2+3+4+5+6)*0.5 = 10.5
        state=np.zeros(2, dtype=np.float32),
        positions=[0, 5, 18],
        workgroups="per_row",
        phase="prefill",
        pos_offset=0,
    )
    assert out_cold.shape == (19, 17)
    assert st_cold is not None and st_cold.tolist() == [1.0, 6.0]
    expected = x.copy()
    for p in [0, 5, 18]:
        expected[p] += 10.5 + p * 2.0
    assert _max_abs(out_cold, expected) < 1e-5

    _, st_warm = melatonin.run_custom_wgsl(
        wgsl,
        x[:1],
        params=[0.5],
        uniforms=[3, 1],
        state=np.zeros(2, dtype=np.float32),
        workgroups="per_row",
        phase="decode",
        pos_offset=5,
    )
    assert st_warm is not None and st_warm.tolist() == [0.0, 3.0]

    # 2. > 65,535 rows without any model fixture
    big_x = np.zeros((70_000, 2), dtype=np.float32)
    big_out, big_st = melatonin.run_custom_wgsl(
        wgsl,
        big_x,
        params=[1.0],
        uniforms=[2, 1],  # acc = (1+2)*1.0 = 3.0
        positions="all",
        workgroups="per_row",
    )
    assert big_st is None
    assert big_out.shape == (70_000, 2)
    for r in [0, 1, 65_534, 65_535, 69_999]:
        assert abs(big_out[r, 0] - (3.0 + r)) < 1e-2
    print("\n[v0.3 run_custom_wgsl] uniform barrier loop, cold flag, d=17, and 70,000 rows passed")


def test_v03_moe_last_read_compact_parity():
    """Verify read-only Last and subset reads on MoE mlp.act match full ReadFull bit-for-bit."""
    ckpt_moe = FIXTURES / "qwen3_moe_tiny"
    lm = melatonin.Model.load(str(ckpt_moe))
    tokens = [1, 7, 15, 23, 31, 42]

    hp_all = melatonin.HookProgram()
    hp_all.read("blocks.0.mlp.act", tag="all")
    all_act = lm.forward(tokens, hooks=hp_all).reads["all"]  # [1, 6, E*I]

    # Last ReadUnits + inactive ScaleShiftUnits write on the same site
    n_ids = [0, 3, all_act.shape[-1] // 2, all_act.shape[-1] - 1]
    hp_last = melatonin.HookProgram()
    hp_last.scale_shift_units("blocks.0.mlp.act", [3], 0.0, 9.0)
    hp_last.read_units("blocks.0.mlp.act", n_ids, tag="last_u", positions="last")
    prep = lm.prepare_hooks(hp_last)
    prep.set_active([False, True])
    out_last, uploads = lm.forward_prepared(tokens, prepared=prep)
    assert uploads == 0
    assert _max_abs(out_last.reads["last_u"], all_act[:, -1:, n_ids]) == 0.0

    # Sparse subset ReadFull
    hp_sub = melatonin.HookProgram()
    hp_sub.read("blocks.0.mlp.act", tag="sub", positions=[0, 2, 5])
    out_sub = lm.forward(tokens, hooks=hp_sub)
    assert _max_abs(out_sub.reads["sub"], all_act[:, [0, 2, 5], :]) == 0.0
    print("\n[v0.3 MoE compact read] Last ReadUnits (0 uploads) & subset ReadFull bit-exact (0.0 diff)")


def test_v03_before_writes_read_on_live_model():
    """Verify before_writes=True reads run before writes on the same site even when appended after writes."""
    import json

    ckpt = FIXTURES / "qwen3_tiny"
    lm = melatonin.Model.load(str(ckpt))
    d = lm.info["hidden_size"]
    tokens = [3, 11, 27, 45]
    vec = np.linspace(-0.25, 0.25, d, dtype=np.float32)

    hp_base = melatonin.HookProgram()
    hp_base.read("blocks.0.resid_post", tag="base")
    base_resid = lm.forward(tokens, hooks=hp_base).reads["base"]

    # Append before_writes=True and post-write reads AFTER an Add write (preserving write's action_id=0)
    hp = melatonin.HookProgram()
    hp.add("blocks.0.resid_post", vec, scale=1.0)
    hp.read("blocks.0.resid_post", tag="pre", before_writes=True)
    hp.read("blocks.0.resid_post", tag="post", before_writes=False)
    wire_json, wire_bufs = hp.to_wire()
    parsed = json.loads(wire_json)
    assert parsed["actions"][0]["op"] == "add"
    assert parsed["actions"][1]["before_writes"] is True
    assert "before_writes" not in parsed["actions"][2]

    prep = lm.prepare_hooks_from_wire(wire_json, wire_bufs)
    out, _ = lm.forward_prepared(tokens, prepared=prep)
    assert _max_abs(out.reads["pre"], base_resid) == 0.0
    assert _max_abs(out.reads["post"], base_resid + vec) < 1e-6

    # Disable action_id=0 (the write) while keeping both reads active -> both match base_resid
    prep.set_active([False, True, True])
    out_off, _ = lm.forward_prepared(tokens, prepared=prep)
    assert _max_abs(out_off.reads["pre"], base_resid) == 0.0
    assert _max_abs(out_off.reads["post"], base_resid) == 0.0
    print("\n[v0.3 before_writes] appended pre-write read matched unsteered resid_post (0.0 diff)")


def test_v031_logits_modes_and_return_logits_skip():
    """Verify logits='none' | 'last' | {'positions': [...]} parity on Qwen3 & Gemma3 (softcap) and return_logits=False skip."""
    for name in ("qwen3_tiny", "gemma3_tiny"):
        lm = melatonin.Model.load(str(FIXTURES / name))
        tokens = [1, 5, 11, 19, 27, 33, 41, 55]

        out_all = lm.forward(tokens, logits="all")
        out_last = lm.forward(tokens, logits="last")
        out_pos = lm.forward(tokens, logits={"positions": [0, 3, 7]})
        out_pos_list = lm.forward(tokens, logits=[0, 3, 7])
        out_none = lm.forward(tokens, logits="none")
        out_ret_false = lm.forward(tokens, return_logits=False)

        assert out_all.logits is not None and out_all.logits.shape[:2] == (1, len(tokens))
        assert out_last.logits is not None and out_last.logits.shape[:2] == (1, 1)
        assert out_pos.logits is not None and out_pos.logits.shape[:2] == (1, 3)
        assert out_none.logits is None
        assert out_ret_false.logits is None

        err_last = _max_abs(out_last.logits, out_all.logits[:, -1:, :])
        err_pos = _max_abs(out_pos.logits, out_all.logits[:, [0, 3, 7], :])
        err_pos_list = _max_abs(out_pos_list.logits, out_pos.logits)
        assert err_last < 1e-5, f"{name} last logits err={err_last}"
        assert err_pos < 1e-5, f"{name} positions logits err={err_pos}"
        assert err_pos_list == 0.0

        # Active hook on "logits" + logits="none" raises RuntimeError, while logits="last" runs hook and returns last row
        hp_logits = melatonin.HookProgram()
        hp_logits.add("logits", np.full(lm.info["vocab_size"], 0.25, dtype=np.float32))
        with pytest.raises(RuntimeError):
            lm.forward(tokens, hooks=hp_logits, logits="none")
        out_hook_last = lm.forward(tokens, hooks=hp_logits, logits="last")
        assert _max_abs(out_hook_last.logits, out_all.logits[:, -1:, :] + 0.25) < 1e-5

        # Prepared forward also respects logits modes
        hp_r = melatonin.HookProgram()
        hp_r.read("blocks.0.resid_post", tag="r0", positions="last")
        prep = lm.prepare_hooks(hp_r)
        out_p, _ = lm.forward_prepared(tokens, prepared=prep, logits="last")
        assert out_p.logits is not None and out_p.logits.shape[:2] == (1, 1)
        assert _max_abs(out_p.logits, out_last.logits) == 0.0
        assert out_p.reads["r0"].shape == (1, 1, lm.info["hidden_size"])
    print("\n[v0.3.1 logits modes] Qwen3 & Gemma3 (softcap) all/last/positions/none parity passed")


def test_v031_resident_lens_matrix_parity():
    """Verify resident LensMatrix ([d, d] and stacked [L, d, d]) matches inline lens_read & s_lens_footprint bit-for-bit."""
    lm = melatonin.Model.load(str(FIXTURES / "qwen3_tiny"))
    d = lm.info["hidden_size"]
    rng = np.random.default_rng(31)
    vecs = rng.standard_normal((4, d)).astype(np.float32) * 0.2
    j0 = (np.eye(d, dtype=np.float32) + rng.standard_normal((d, d)).astype(np.float32) * 0.05)
    j1 = (np.eye(d, dtype=np.float32) * 0.8 + rng.standard_normal((d, d)).astype(np.float32) * 0.05)
    stacked = np.stack([j0, j1], axis=0)

    h_single = lm.create_lens_matrix(j0)
    assert isinstance(h_single, melatonin.LensMatrix)
    assert h_single.d_model == d and h_single.num_layers == 1 and h_single.byte_size == d * d * 4

    h_stack = lm.create_lens_matrix(stacked)
    assert h_stack.d_model == d and h_stack.num_layers == 2 and h_stack.byte_size == 2 * d * d * 4

    probes = [0, 3, 17, 63]
    ref0 = lm.lens_read(vecs, lens_matrix=j0, top_k=8, probe_token_ids=probes)
    got0 = lm.lens_read(vecs, lens_matrix=h_single, top_k=8, probe_token_ids=probes)
    assert np.array_equal(ref0["top_ids"], got0["top_ids"])
    assert _max_abs(ref0["top_probs"], got0["top_probs"]) == 0.0
    assert _max_abs(ref0["probe_probs"], got0["probe_probs"]) == 0.0

    ref1 = lm.lens_read(vecs, lens_matrix=j1, top_k=8, probe_token_ids=probes)
    got1 = lm.lens_read(vecs, lens_matrix=h_stack, lens_layer=1, top_k=8, probe_token_ids=probes)
    assert np.array_equal(ref1["top_ids"], got1["top_ids"])
    assert _max_abs(ref1["top_probs"], got1["top_probs"]) == 0.0

    # Out-of-range layer raises RuntimeError
    with pytest.raises(RuntimeError):
        lm.lens_read(vecs, lens_matrix=h_stack, lens_layer=2)

    # S-lens footprint with resident k_matrix
    mean_e = rng.standard_normal(d).astype(np.float32) * 0.05
    fp_ref = lm.s_lens_footprint(vecs, mean_e, k_matrix=j1, top_k=6, probe_token_ids=probes)
    fp_got = lm.s_lens_footprint(vecs, mean_e, k_matrix=h_stack, k_layer=1, top_k=6, probe_token_ids=probes)
    assert np.array_equal(fp_ref["top_ids"], fp_got["top_ids"])
    assert _max_abs(fp_ref["top_scores"], fp_got["top_scores"]) == 0.0
    assert _max_abs(fp_ref["probe_scores"], fp_got["probe_scores"]) == 0.0
    print("\n[v0.3.1 resident LensMatrix] single [d,d] & stacked [L,d,d] matched inline bit-for-bit (0.0 diff)")


def test_v031_session_truncate_dense_sliding_and_refuse_recurrent():
    """Verify Session.truncate on dense KV (qwen3), sliding-window KV (gemma3), and refusal on DeltaNet (qwen3_5)."""
    prefix = [2, 6, 10, 14, 18, 22]
    branch_a = [30, 31, 32]
    branch_b = [40, 41, 42]

    for name in ("qwen3_tiny", "gemma3_tiny"):
        lm = melatonin.Model.load(str(FIXTURES / name))

        # Reference fresh prefix + branch_b
        sess_ref = lm.new_session(32)
        lm.forward(prefix, session=sess_ref, logits="none")
        ref_out = lm.forward(branch_b, session=sess_ref, logits="all")

        # Forked session: prefill prefix, decode branch_a, truncate back to len(prefix), run branch_b
        sess = lm.new_session(32)
        sess.declare_state("foot", 4)
        sess.write_state("foot", np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
        lm.forward(prefix, session=sess, logits="none")
        for tok in branch_a:
            lm.forward([tok], session=sess, logits="none")
        assert sess.pos == len(prefix) + len(branch_a)
        assert sess.step == len(branch_a)

        sess.truncate(len(prefix))
        assert sess.pos == len(prefix) and sess.step == 0
        assert _max_abs(sess.read_state("foot"), np.zeros(4, dtype=np.float32)) == 0.0
        fork_out = lm.forward(branch_b, session=sess, logits="all")
        assert _max_abs(fork_out.logits, ref_out.logits) == 0.0

        # Truncate mid-prefix (to 3) also matches a fresh 3-token prefix + branch_b
        sess_ref3 = lm.new_session(32)
        lm.forward(prefix[:3], session=sess_ref3, logits="none")
        ref3_out = lm.forward(branch_b, session=sess_ref3, logits="all")

        sess.truncate(3)
        assert sess.pos == 3 and sess.step == 0
        fork3_out = lm.forward(branch_b, session=sess, logits="all")
        assert _max_abs(fork3_out.logits, ref3_out.logits) < 1e-5

    # Recurrent Gated DeltaNet (qwen3_5_tiny): refuse 0 < len < pos, allow len == pos and len == 0
    lm35 = melatonin.Model.load(str(FIXTURES / "qwen3_5_tiny"))
    s35 = lm35.new_session(32)
    lm35.forward(prefix, session=s35, logits="none")
    s35.truncate(len(prefix))  # no-op succeeds
    with pytest.raises(RuntimeError, match="recurrent Gated DeltaNet"):
        s35.truncate(3)
    assert s35.pos == len(prefix)
    s35.truncate(0)
    assert s35.pos == 0 and s35.step == 0
    print("\n[v0.3.1 Session.truncate] dense & sliding-window KV exact (0.0 diff); DeltaNet refused cleanly")


def test_v042_norm_weights_hf_parity():
    """Verify norm_sites() and norm_weights(site) against HF norm modules on tiny Gemma3/GPT2/Pythia,
    real google/gemma-3-270m (f16), and real stdlogits/drowse-web-gemma3-1b (q4 MLC pre-offset)."""
    import importlib.util
    import sys

    from _parity_helpers import find_hf_snapshot

    # 1. Tiny Gemma 3 (ZeroCentered RMSNorm: effective gain = 1 + hf.weight)
    g3_dir = FIXTURES / "gemma3_tiny"
    g3_hf = AutoModelForCausalLM.from_pretrained(g3_dir, dtype=torch.float32).eval()
    g3_m = melatonin.Model.load(str(g3_dir))
    g3_sites = set(g3_m.norm_sites())
    assert {
        "blocks.0.ln1",
        "blocks.0.attn.post_norm",
        "blocks.0.ln2",
        "blocks.0.mlp.post_norm",
        "blocks.0.attn.q_norm",
        "blocks.0.attn.k_norm",
        "norm_final",
    }.issubset(g3_sites)

    def _check_gemma_norms(mel_model, hf_model, sample_layers, *, pre_offset: bool, tol=1e-6):
        rng_n = np.random.default_rng(77)
        layers = hf_model.model.layers
        for l in sample_layers:
            blk = layers[l]
            checks = [
                (f"blocks.{l}.ln1", blk.input_layernorm),
                (f"blocks.{l}.input_layernorm", blk.input_layernorm),
                (f"blocks.{l}.ln1.out", blk.input_layernorm),
                (f"blocks.{l}.attn.post_norm", blk.post_attention_layernorm),
                (f"blocks.{l}.post_attention_layernorm", blk.post_attention_layernorm),
                (f"blocks.{l}.ln2", blk.pre_feedforward_layernorm),
                (f"blocks.{l}.pre_feedforward_layernorm", blk.pre_feedforward_layernorm),
                (f"blocks.{l}.mlp.post_norm", blk.post_feedforward_layernorm),
                (f"blocks.{l}.post_feedforward_layernorm", blk.post_feedforward_layernorm),
                (f"blocks.{l}.attn.q_norm", blk.self_attn.q_norm),
                (f"blocks.{l}.attn.k_norm", blk.self_attn.k_norm),
            ]
            for site, mod in checks:
                nw = mel_model.norm_weights(site)
                assert nw["kind"] == "rms_norm"
                assert nw["bias"] is None
                raw_w = mod.weight.detach().cpu().float().numpy()
                expected = raw_w if pre_offset else (1.0 + raw_w)
                diff = _max_abs(nw["weight"], expected)
                assert diff <= tol, f"{site} diff={diff} > {tol}"
                # Also verify nw["weight"] reproduces mod(x) directly
                x = torch.from_numpy(rng_n.standard_normal((2, len(expected))).astype(np.float32))
                with torch.no_grad():
                    y_ref = mod(x).float().numpy()
                x_np = x.numpy()
                inv_rms = 1.0 / np.sqrt(np.mean(x_np * x_np, axis=-1, keepdims=True) + nw["eps"])
                y_got = x_np * inv_rms * nw["weight"]
                assert np.allclose(y_got, y_ref, rtol=1e-5, atol=1e-5), f"{site} forward check failed"
        nw_f = mel_model.norm_weights("norm_final")
        raw_f = hf_model.model.norm.weight.detach().cpu().float().numpy()
        exp_f = raw_f if pre_offset else (1.0 + raw_f)
        assert _max_abs(nw_f["weight"], exp_f) <= tol

    _check_gemma_norms(g3_m, g3_hf, [0, len(g3_hf.model.layers) - 1], pre_offset=False, tol=0.0)
    del g3_m, g3_hf

    # 2. GPT-2 & Pythia (LayerNorm with weight + bias, no post_attention residual norm)
    for repo_id, fallback_name in (
        ("openai-community/gpt2", "real_gpt2"),
        ("EleutherAI/pythia-70m", "real_pythia_70m"),
    ):
        cdir = find_hf_snapshot(repo_id) or (FIXTURES / fallback_name)
        if not cdir.exists():
            continue
        hf = AutoModelForCausalLM.from_pretrained(
            cdir, dtype=torch.float32, local_files_only=True
        ).eval()
        lm = melatonin.Model.load(str(cdir))
        assert "blocks.0.attn.post_norm" not in lm.norm_sites()
        with pytest.raises(RuntimeError):
            lm.norm_weights("blocks.0.attn.post_norm")
        if "gpt2" in fallback_name:
            blk0 = hf.transformer.h[0]
            pairs = [
                ("blocks.0.ln1", blk0.ln_1),
                ("blocks.0.ln2", blk0.ln_2),
                ("norm_final", hf.transformer.ln_f),
            ]
        else:
            blk0 = hf.gpt_neox.layers[0]
            pairs = [
                ("blocks.0.ln1", blk0.input_layernorm),
                ("blocks.0.ln2", blk0.post_attention_layernorm),
                ("norm_final", hf.gpt_neox.final_layer_norm),
            ]
        for site, mod in pairs:
            nw = lm.norm_weights(site)
            assert nw["kind"] == "layer_norm"
            assert nw["bias"] is not None
            assert _max_abs(nw["weight"], mod.weight.detach().cpu().float().numpy()) == 0.0
            assert _max_abs(nw["bias"], mod.bias.detach().cpu().float().numpy()) == 0.0
        del lm, hf

    # 3. Real google/gemma-3-270m (f16 safetensors, ZeroCentered 1 + w)
    g270_snap = find_hf_snapshot("google/gemma-3-270m")
    if g270_snap is not None:
        g270_hf = AutoModelForCausalLM.from_pretrained(
            g270_snap, dtype=torch.float32, local_files_only=True
        ).eval()
        g270_m = melatonin.Model.load(str(g270_snap), weight_dtype="f16")
        n_l = len(g270_hf.model.layers)
        _check_gemma_norms(g270_m, g270_hf, [0, n_l // 2, n_l - 1], pre_offset=False, tol=0.0)
        del g270_m, g270_hf

    # 4. Real stdlogits/drowse-web-gemma3-1b (q4 MLC pre-offset norms)
    g1b_snap = find_hf_snapshot("stdlogits/drowse-web-gemma3-1b")
    oracle_path = Path.home() / "Work" / "drowse.ai" / "browser-runtime" / "mlc_q4_torch.py"
    if (
        g1b_snap is not None
        and (g1b_snap / "tensor-cache.json").exists()
        and any(g1b_snap.glob("params_shard_*.bin"))
        and oracle_path.exists()
    ):
        spec = importlib.util.spec_from_file_location("mlc_q4_torch", oracle_path)
        assert spec is not None and spec.loader is not None
        oracle_mod = importlib.util.module_from_spec(spec)
        sys.modules["mlc_q4_torch"] = oracle_mod
        spec.loader.exec_module(oracle_mod)
        g1b_hf = oracle_mod.build_transformers_model(g1b_snap, device="cpu").eval()
        g1b_m = melatonin.Model.load(str(g1b_snap))
        n_l = len(g1b_hf.model.layers)
        _check_gemma_norms(g1b_m, g1b_hf, [0, n_l // 2, n_l - 1], pre_offset=True, tol=0.0)
        del g1b_m, g1b_hf

    print("\n[v0.4.2 norm_weights] Gemma3 (tiny + 270m f16 + 1b q4 MLC) & GPT2/Pythia LayerNorm exact")


def test_v042_top_k_and_forward_top_k_parity():
    """Verify exact device-side top_k (k=1024 on 262k vocab, ties, extremes, bias+penalties)
    and model.forward_top_k against host sorting."""
    rng = np.random.default_rng(4242)

    def _host_topk(row: np.ndarray, k: int, bias=None, penalties=None):
        adj = row.astype(np.float32).copy()
        if penalties is not None:
            pres = np.float32(penalties.get("presence", 0.0))
            freq = np.float32(penalties.get("frequency", 0.0))
            if pres != 0.0 or freq != 0.0:
                for tid, cnt in (penalties.get("counts") or {}).items():
                    if cnt > 0:
                        adj[int(tid)] = np.float32(adj[int(tid)] - (freq * np.float32(cnt) + pres))
        if bias is not None:
            for tid, val in bias.items():
                adj[int(tid)] = np.float32(adj[int(tid)] + np.float32(val))
        # Exact IEEE-754 order with -0.0 == +0.0 and lower-id tie breaking
        raw_u = adj.view(np.uint32)
        canon = np.where((raw_u & np.uint32(0x7FFFFFFF)) == 0, np.uint32(0), raw_u)
        ordered = np.where(
            (canon & np.uint32(0x80000000)) != 0,
            ~canon,
            canon ^ np.uint32(0x80000000),
        )
        # Lexsort: primary key -ordered (descending), secondary key id (ascending)
        ids = np.arange(len(adj), dtype=np.uint32)
        order = np.lexsort((ids, np.uint32(0xFFFFFFFF) - ordered))[:k]
        return order.astype(np.uint32), adj[order]

    # 1. Random 262,144 vocab with k=1024, sparse bias + presence/frequency penalties
    row = (rng.standard_normal(262_144) * 5.0).astype(np.float32)
    row[1000:1300] = np.float32(15.5)  # deliberate ties
    bias = {7: 18.0, 262_140: 22.0, 1000: -4.0, 50_000: 16.0}
    penalties = {"presence": 0.6, "frequency": 0.25, "counts": {7: 4, 262_140: 1, 1000: 2, 99: 0}}
    got = melatonin.top_k(row, 1024, bias=bias, penalties=penalties)
    exp_ids, exp_logits = _host_topk(row, 1024, bias=bias, penalties=penalties)
    assert np.array_equal(got["ids"], exp_ids)
    assert np.array_equal(got["logits"].view(np.uint32), exp_logits.view(np.uint32))

    # 2. All-equal 262k row mixing -0.0 and +0.0 -> lowest 1024 ids
    zeros = np.where(np.arange(262_144) % 2 == 0, np.float32(0.0), np.float32(-0.0))
    got_z = melatonin.top_k(zeros, 1024)
    assert np.array_equal(got_z["ids"], np.arange(1024, dtype=np.uint32))

    # 3. Model.forward_top_k matches forward(logits="last") + host sort bit-for-bit
    lm = melatonin.Model.load(str(FIXTURES / "qwen3_tiny"))
    tokens = [3, 9, 15, 27]
    hp = melatonin.HookProgram()
    hp.read("blocks.0.resid_post", tag="r0")
    prep = lm.prepare_hooks(hp)

    sess_ref = lm.new_session(32)
    out_ref = lm.forward(tokens, session=sess_ref, hooks=prep, logits="last")
    last_row = np.asarray(out_ref.logits)[0, 0]

    sess_tk = lm.new_session(32)
    f_bias = {2: 3.5, 19: -2.0}
    f_pen = {"presence": 0.5, "frequency": 0.2, "counts": {2: 2, 5: 3}}
    tk = lm.forward_top_k(tokens, 64, session=sess_tk, hooks=prep, bias=f_bias, penalties=f_pen)
    exp_f_ids, exp_f_logits = _host_topk(last_row, 64, bias=f_bias, penalties=f_pen)
    assert np.array_equal(tk["ids"], exp_f_ids)
    assert np.array_equal(tk["logits"].view(np.uint32), exp_f_logits.view(np.uint32))
    assert _max_abs(tk["reads"]["r0"], out_ref.reads["r0"]) == 0.0
    print("\n[v0.4.2 top_k] 262k k=1024 + ties + bias/penalties + forward_top_k exact (bit-for-bit)")


def test_v05_lens_read_layers_and_fused_aggregate_parity():
    """Verify single-submission multi-layer lens_read_layers + fused full-vocab aggregate against
    both per-layer lens_read and exact host float64 full-vocab math (Qwen3 and Gemma3 softcap)."""
    rng = np.random.default_rng(5050)
    for name in ("qwen3_tiny", "gemma3_tiny"):
        ckpt = FIXTURES / name
        hf = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.float32)
        hf.eval()
        lm = melatonin.Model.load(str(ckpt))
        d = lm.info["hidden_size"]
        n_layers = lm.info["num_layers"]
        v = lm.info["vocab_size"]

        hp = melatonin.HookProgram()
        for l in range(n_layers):
            hp.read(f"blocks.{l}.resid_post", tag=f"r.{l}", positions="last")
        out = lm.forward([2, 7, 13, 29], hooks=hp, logits="last")
        vecs = np.stack([out.reads[f"r.{l}"][0, 0] for l in range(n_layers)], axis=0).astype(
            np.float32
        )

        # Build per-layer resident LensMatrix handles + stacked LensMatrix (with layer 0 as None/identity in list test)
        j_list = [
            (np.eye(d, dtype=np.float32) + rng.standard_normal((d, d)).astype(np.float32) * 0.1)
            for _ in range(n_layers)
        ]
        handles = [lm.create_lens_matrix(j) for j in j_list]
        stacked = lm.create_lens_matrix(np.stack(j_list, axis=0))
        probes = [0, 3, 17, v // 2, v - 1]
        top_k = 12
        agg_w = 16

        # 1. List of per-layer handles with fused aggregate
        res_list = lm.lens_read_layers(
            vecs,
            lens_matrices=handles,
            top_k=top_k,
            probe_token_ids=probes,
            aggregate_top_w=agg_w,
        )
        # 2. Stacked LensMatrix must match list-of-handles bit-for-bit
        res_stacked = lm.lens_read_layers(
            vecs,
            lens_matrices=stacked,
            top_k=top_k,
            probe_token_ids=probes,
            aggregate_top_w=agg_w,
        )
        assert np.array_equal(res_list["top_ids"], res_stacked["top_ids"])
        assert np.array_equal(res_list["top_probs"], res_stacked["top_probs"])
        assert np.array_equal(res_list["probe_probs"], res_stacked["probe_probs"])
        assert np.array_equal(res_list["aggregate"]["ids"], res_stacked["aggregate"]["ids"])
        assert np.array_equal(
            res_list["aggregate"]["strengths"], res_stacked["aggregate"]["strengths"]
        )
        assert np.array_equal(
            res_list["aggregate"]["per_layer_probs"],
            res_stacked["aggregate"]["per_layer_probs"],
        )

        # 3. aggregate_top_w=None returns aggregate=None and identical per-layer outputs
        res_noagg = lm.lens_read_layers(
            vecs, lens_matrices=handles, top_k=top_k, probe_token_ids=probes
        )
        assert res_noagg["aggregate"] is None
        assert np.array_equal(res_noagg["top_ids"], res_list["top_ids"])

        # 4. Exact comparison against per-layer lens_read AND exact host float64 full-vocab math
        softcap = getattr(hf.config, "final_logit_softcapping", None)
        host_probs = []
        with torch.no_grad():
            for l in range(n_layers):
                single = lm.lens_read(
                    vecs[l : l + 1],
                    lens_matrix=handles[l],
                    top_k=top_k,
                    probe_token_ids=probes,
                )
                assert np.array_equal(res_list["top_ids"][l], single["top_ids"][0])
                assert _max_abs(res_list["top_probs"][l], single["top_probs"][0]) < 1e-5
                assert _max_abs(res_list["probe_probs"][l], single["probe_probs"][0]) < 1e-5
                assert abs(float(res_list["logsumexp"][l] - single["logsumexp"][0])) < 1e-4

                h_t = torch.from_numpy(vecs[l : l + 1]) @ torch.from_numpy(j_list[l]).T
                normed = hf.model.norm(h_t)
                logits = hf.lm_head(normed).to(torch.float64)
                if softcap is not None:
                    logits = float(softcap) * torch.tanh(logits / float(softcap))
                lse = torch.logsumexp(logits, dim=-1)
                probs = torch.exp(logits - lse[:, None])[0].numpy()
                host_probs.append(probs)

        host_probs_arr = np.stack(host_probs, axis=0)  # [L, V]
        host_strength = host_probs_arr.mean(axis=0)  # [V]
        ref_agg_ids = np.argsort(-host_strength, kind="stable")[:agg_w].astype(np.uint32)
        ref_agg_str = host_strength[ref_agg_ids]
        ref_agg_per_layer = host_probs_arr[:, ref_agg_ids].T  # [w, L]

        agg = res_list["aggregate"]
        assert np.array_equal(agg["ids"], ref_agg_ids)
        str_err = _max_abs(agg["strengths"], ref_agg_str)
        pl_err = _max_abs(agg["per_layer_probs"], ref_agg_per_layer)
        print(f"\n[v0.5.0 lens_read_layers {name}] agg_str_err={str_err:.2e} per_layer_err={pl_err:.2e}")
        assert str_err < 1e-5
        assert pl_err < 1e-5


def test_v05_encoder_only_sae_and_packed_reads_parity():
    """Verify encoder-only SAE (w_dec=None) matches full SAE, rejects decode, honours max_act,
    and multi-layer packed last-position reads match full reads."""
    ckpt = FIXTURES / "qwen3_tiny"
    lm = melatonin.Model.load(str(ckpt))
    d = lm.info["hidden_size"]
    n_layers = lm.info["num_layers"]
    f = 256
    rng = np.random.default_rng(5051)

    # Packed multi-layer last-position reads + logits="last" vs full logits="all"
    tokens = [1, 5, 9, 17, 25]
    hp_last = melatonin.HookProgram()
    hp_all = melatonin.HookProgram()
    for l in range(n_layers):
        hp_last.read(f"blocks.{l}.resid_post", tag=f"r.{l}", positions="last")
        hp_all.read(f"blocks.{l}.resid_post", tag=f"r.{l}", positions="all")
    prep_last = lm.prepare_hooks(hp_last)
    out_last = lm.forward(tokens, hooks=prep_last, logits="last")
    out_all = lm.forward(tokens, hooks=hp_all, logits="all")
    assert _max_abs(out_last.logits[:, 0, :], out_all.logits[:, -1, :]) < 1e-6
    for l in range(n_layers):
        assert _max_abs(out_last.reads[f"r.{l}"][:, 0, :], out_all.reads[f"r.{l}"][:, -1, :]) == 0.0

    # Encoder-only SAE parity
    x = out_all.reads["r.0"][0]  # [T, d]
    w_enc = (rng.standard_normal((f, d)) * 0.25).astype(np.float32)
    b_enc = (rng.standard_normal(f) * 0.1).astype(np.float32)
    w_dec = (rng.standard_normal((d, f)) * 0.25).astype(np.float32)
    b_dec = (rng.standard_normal(d) * 0.1).astype(np.float32)
    thresh = np.abs(rng.standard_normal(f) * 0.2).astype(np.float32)
    max_act = (np.abs(rng.standard_normal(f)) + 0.5).astype(np.float32)

    sae_full = lm.create_sae(w_enc, b_enc, w_dec, b_dec=b_dec, threshold=thresh, subtract_b_dec=True)
    sae_enc = lm.create_sae(w_enc, b_enc, b_dec=b_dec, threshold=thresh, subtract_b_dec=True)
    sae_norm = lm.create_sae(
        w_enc, b_enc, b_dec=b_dec, threshold=thresh, max_act=max_act, subtract_b_dec=True
    )

    assert sae_full.has_decoder is True
    assert sae_enc.has_decoder is False
    assert sae_enc.byte_size < sae_full.byte_size * 0.6

    a_full = lm.sae_encode(sae_full, x)
    a_enc = lm.sae_encode(sae_enc, x)
    a_norm = lm.sae_encode(sae_norm, x)
    assert np.array_equal(a_full, a_enc)
    assert _max_abs(a_norm, a_enc / max_act) < 1e-6

    tk_full = lm.sae_encode_topk(sae_full, x, top_k=16)
    tk_enc = lm.sae_encode_topk(sae_enc, x, top_k=16)
    assert np.array_equal(tk_full["ids"], tk_enc["ids"])
    assert np.array_equal(tk_full["acts"], tk_enc["acts"])

    with pytest.raises(RuntimeError, match="encoder-only"):
        lm.sae_decode(sae_enc, a_enc)
    print("\n[v0.5.0 encoder-only SAE + packed reads] exact parity & VRAM halved")
