"""`melatonin.LensBundle` against `rslens` itself, on random bundles it writes."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import melatonin
from _parity_helpers import FIXTURES, ensure_fixture

rslens_bundle = pytest.importorskip("rslens.bundle")
from rslens.metric import RSLenses, embed_gram, readout_gram  # noqa: E402

KINDS = ("r_write", "r_read", "s_read", "s_write")
POINTS = ("in", "mid", "out")
VARIANTS = {
    "full": {},
    "no_gamma": {"gamma": False, "final_norm": False},
    "zero_hessians": {"zero_hessians": True},
    "rank_deficient": {"cov_rank": 0.3},
    "layernorm": {"centred": True},
    # No noise floor and an exact null mode in the readout Gram: the pseudoinverse branch.
    "layernorm_zero_hessians": {"centred": True, "zero_hessians": True},
    "f16": {"dtype": torch.float16},
}
# Bounds on ||ours - rslens||_F / ||rslens||_F. Largest measured with rslens' Grams: r_write
# 1.5e-11 and s_read 6e-17 (both the same f32 values), r_read 4.3e-7, s_write 3.9e-6. The last
# is rslens rounding its polar factor to f32 before multiplying by S, at a condition number of
# 6e5: against the same product in f64 it is 2e-8.
TOLERANCE = {"r_write": 1e-7, "r_read": 2e-6, "s_read": 1e-7, "s_write": 1e-5}
# For an f16 bundle rslens also rounds a conditioned lens back to f16 (we return f32): 2.2e-4.
F16_TOLERANCE = TOLERANCE | {"r_write": 4e-4, "s_read": 4e-4}


def tolerance(variant: str) -> dict[str, float]:
    return F16_TOLERANCE if variant == "f16" else TOLERANCE


def random_lenses(
    n_layers: int,
    d: int,
    seed: int,
    *,
    zero_hessians: bool = False,
    cov_rank: float = 1.0,
    centred: bool = False,
    gamma: bool = True,
    final_norm: bool = True,
) -> RSLenses:
    g = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=g)

    def lenses(n):
        return 0.7 * torch.eye(d) + 0.6 * randn(n, d, d) / d**0.5

    def psd(n, rank, scale):
        x = randn(n, d, max(1, int(rank * d)))
        decay = torch.logspace(0, -1.5, x.shape[-1])
        x = x * decay
        return scale * (x @ x.mT) / d

    def hessian(n):
        return torch.zeros(n, d, d) if zero_hessians else psd(n, 1.0, 0.5)

    def scale(n):
        return 0.5 + torch.rand(n, d, generator=g) * 2.0

    R_in, R_mid, R_out = lenses(1), lenses(n_layers), lenses(n_layers)
    HR_out_out, HR_out_in = hessian(n_layers), hessian(n_layers)
    # As `fit_rs_lenses` pads a penultimate R-lens.
    R_out[-1] = torch.eye(d)
    HR_out_out[-1] = 0
    HR_out_in[-1] = 0
    return RSLenses(
        S_mid=lenses(n_layers),
        S_out=lenses(n_layers),
        R_mid=R_mid,
        R_out=R_out,
        R_in=R_in,
        cov_in=psd(n_layers + 1, cov_rank, 1.0),
        cov_mid=psd(n_layers, cov_rank, 1.0),
        HR_mid_out=hessian(n_layers),
        HR_mid_in=hessian(n_layers),
        HR_out_out=HR_out_out,
        HR_out_in=HR_out_in,
        HR_in_out=hessian(1),
        HR_in_in=hessian(1),
        HS_mid_out=hessian(n_layers),
        HS_mid_in=hessian(n_layers),
        HS_out_out=hessian(n_layers),
        HS_out_in=hessian(n_layers),
        gamma_in=scale(n_layers + 1) if gamma else None,
        gamma_mid=scale(n_layers) if gamma else None,
        final_norm_weight=scale(1)[0] if final_norm else None,
        final_norm_centred=centred,
        r_target_layer=n_layers - 2,
    )


def vocab(d: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    v = 3 * d + 7
    return torch.randn(v, d, generator=g), torch.randn(v, d, generator=g) * 0.1


def save(tmp_path, variant: str, n_layers: int, d: int):
    options = dict(VARIANTS[variant])
    dtype = options.pop("dtype", None)
    path = tmp_path / f"{variant}.safetensors"
    rslens_bundle.save_rs_lenses(path, random_lenses(n_layers, d, 11, **options), dtype=dtype)
    return path


def reference(lenses: RSLenses, point: str, l: int, W_U, W_E) -> dict[str, torch.Tensor]:
    r_key = lenses._canon_r_key(point, l)
    s_key = lenses._canon_s_key(point, l)
    R, S = lenses._r_at(*r_key).float(), lenses._s_at(*s_key).float()
    return {
        "r_write": lenses.r_conditioned(point, l).float(),
        "r_read": R @ lenses.read_metric(point, l, W_U),
        "s_read": lenses.s_conditioned(point, l).float(),
        "s_write": lenses.polar(point, l, W_E).T @ S,
    }


def relative(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.linalg.norm(got.astype(np.float64) - want) / np.linalg.norm(want))


def compare(path, *, rslens_grams: bool) -> dict[str, float]:
    ours = melatonin.LensBundle(str(path))
    lenses, _ = rslens_bundle.load_rs_lenses(path)
    W_U, W_E = vocab(ours.d_model, 5)
    if rslens_grams:
        fnw = lenses.final_norm_weight
        G_U = readout_gram(W_U, final_norm_weight=fnw, centred=lenses.final_norm_centred).numpy()
        G_E = embed_gram(W_E).numpy()
    else:
        G_U = ours.readout_gram(W_U.numpy())
        G_E = ours.embed_gram(W_E.numpy())
        W_U, W_E = W_U.double(), W_E.double()
    worst = dict.fromkeys(KINDS, 0.0)
    for l in range(ours.n_layers):
        for point in POINTS:
            want = reference(lenses, point, l, W_U, W_E)
            got = {
                "r_write": ours.r_write(point, l),
                "r_read": ours.r_read(point, l, G_U),
                "s_read": ours.s_read(point, l),
                "s_write": ours.s_write(point, l, G_E),
            }
            for kind in KINDS:
                worst[kind] = max(worst[kind], relative(got[kind], want[kind].numpy()))
    return worst


@pytest.mark.parametrize("d", [24, 96, 320])
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_matrices_match_rslens(tmp_path, variant, d):
    n_layers = 3 if d < 320 else 2
    path = save(tmp_path, variant, n_layers, d)
    worst = compare(path, rslens_grams=True)
    print(f"\n[lens bundle {variant} d={d}] " + " ".join(f"{k}={v:.1e}" for k, v in worst.items()))
    for kind in KINDS:
        assert worst[kind] < tolerance(variant)[kind], (kind, worst[kind])


# Our Gram against rslens', given its vocabulary in f64. From an f32 one it sums f32 blocks, and
# where no noise floor covers a LayerNorm's null mode (zero Hessians, which a penultimate R-lens
# has at its padded last layer) rslens 1.1.0's rounding decides whether its pseudoinverse keeps the
# mode. 1.1.1 projects it out, and passes with the f32 vocabulary too.
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_matrices_with_own_grams(tmp_path, variant):
    path = save(tmp_path, variant, 3, 96)
    worst = compare(path, rslens_grams=False)
    print(f"\n[lens bundle own grams {variant}] " + " ".join(f"{k}={v:.1e}" for k, v in worst.items()))
    for kind in KINDS:
        assert worst[kind] < tolerance(variant)[kind], (kind, worst[kind])


def test_grams_match_rslens(tmp_path):
    path = save(tmp_path, "layernorm", 2, 64)
    ours = melatonin.LensBundle(path.read_bytes())
    lenses, _ = rslens_bundle.load_rs_lenses(path)
    W_U, W_E = vocab(64, 3)
    kept = list(range(0, W_U.shape[0], 3))
    want_u = readout_gram(
        W_U.double(), kept=torch.tensor(kept), final_norm_weight=lenses.final_norm_weight.double(), centred=True
    ).numpy()
    assert relative(ours.readout_gram(W_U.numpy(), kept), want_u) < 1e-12
    assert relative(ours.embed_gram(W_E.numpy()), embed_gram(W_E.double()).numpy()) < 1e-12


# Both sides multiply through in f32.
LOGIT_TOLERANCE = 5e-6


@pytest.mark.parametrize("centred", [False, True])
def test_logits_match_rslens_reads(tmp_path, centred):
    """The documented way of applying each matrix gives rslens' own read methods."""
    d, n_layers = 48, 3
    path = tmp_path / "apply.safetensors"
    rslens_bundle.save_rs_lenses(path, random_lenses(n_layers, d, 2, centred=centred))
    ours = melatonin.LensBundle(str(path))
    lenses, _ = rslens_bundle.load_rs_lenses(path)
    W_U, W_E = vocab(d, 8)
    G_U, G_E = ours.readout_gram(W_U.numpy()), ours.embed_gram(W_E.numpy())
    x = torch.randn(4, d, generator=torch.Generator().manual_seed(1))

    def unembed(y):
        if centred:
            y = y - y.mean(-1, keepdim=True)
        return (y * lenses.final_norm_weight) @ W_U.T

    m = torch.from_numpy
    worst = 0.0
    for l in range(n_layers):
        for point in POINTS:
            pairs = {
                "r_write": (unembed(x @ m(ours.r_write(point, l)).T), lenses.r_write(l, point, x, W_U)),
                # In f64 for the padded last layer; see test_matrices_with_own_grams.
                "r_read": (unembed(x @ m(ours.r_read(point, l, G_U)).T), lenses.r_read(l, point, x, W_U.double())),
                "s_read": (x @ m(ours.s_read(point, l)) @ W_E.T, lenses.s_read(l, point, x, W_E)),
                "s_write": (x @ m(ours.s_write(point, l, G_E)) @ W_E.T, lenses.s_write(l, point, x, W_E)),
            }
            for kind, (got, want) in pairs.items():
                err = relative(got.numpy(), want.numpy())
                worst = max(worst, err)
                assert err < LOGIT_TOLERANCE, (kind, point, l)
    print(f"\n[lens bundle logits centred={centred}] {worst:.1e}")


def test_metadata_and_refusals(tmp_path):
    path = save(tmp_path, "full", 3, 16)
    bundle = melatonin.LensBundle(path)
    _, meta = rslens_bundle.load_rs_lenses(path)
    assert (bundle.d_model, bundle.n_layers) == (16, 3)
    for key in ("format", "rules", "rules_hash", "kind", "target_layer", "skip_first", "n_docs", "extra"):
        assert bundle.meta[key] == getattr(meta, key), key

    lenses = random_lenses(3, 16, 1)
    lenses.basis = torch.eye(16)
    rslens_bundle.save_rs_lenses(path, lenses)
    with pytest.raises(RuntimeError, match="basis"):
        melatonin.LensBundle(path)
    lenses.basis, lenses.is_bar = None, True
    rslens_bundle.save_rs_lenses(path, lenses)
    with pytest.raises(RuntimeError, match="BAR"):
        melatonin.LensBundle(path)
    with pytest.raises(RuntimeError, match="unknown lens point"):
        bundle.r_write("attn", 0)
    with pytest.raises(RuntimeError, match="out of range"):
        bundle.r_write("mid", 3)


def test_lens_matrix_orientation_on_gpu(tmp_path):
    """`lens_matrix` fed to the GPU ops equals mapping the vectors by the matrix first."""
    ensure_fixture("qwen3_tiny")
    model = melatonin.Model.load(str(FIXTURES / "qwen3_tiny"))
    d = model.info["hidden_size"]
    path = tmp_path / "gpu.safetensors"
    rslens_bundle.save_rs_lenses(path, random_lenses(2, d, 4))
    bundle = melatonin.LensBundle(path)
    W_U, W_E = vocab(d, 6)
    grams = {"r_read": bundle.readout_gram(W_U.numpy()), "s_write": bundle.embed_gram(W_E.numpy())}
    x = np.random.default_rng(0).standard_normal((3, d)).astype(np.float32)

    for kind in ("r_write", "r_read"):
        M = getattr(bundle, kind)("mid", 1, *([grams[kind]] if kind in grams else []))
        lens = bundle.lens_matrix(model, kind, "mid", 1, grams.get(kind))
        got = model.lens_read_layers(x[:1], [lens], top_k=5, probe_token_ids=[1, 2, 3])
        want = model.lens_read_layers(x[:1] @ M.T, top_k=5, probe_token_ids=[1, 2, 3])
        swapped = model.lens_read_layers(x[:1] @ M, top_k=5, probe_token_ids=[1, 2, 3])
        np.testing.assert_allclose(got["probe_probs"], want["probe_probs"], rtol=1e-4)
        assert not np.allclose(got["probe_probs"], swapped["probe_probs"], rtol=1e-2)

    mean_e = np.zeros(d, dtype=np.float32)
    for kind in ("s_read", "s_write"):
        M = getattr(bundle, kind)("mid", 1, *([grams[kind]] if kind in grams else []))
        lens = bundle.lens_matrix(model, kind, "mid", 1, grams.get(kind))
        probes = dict(top_k=5, probe_token_ids=[1, 2, 3])
        got = model.s_lens_footprint(x, mean_e, k_matrix=lens, **probes)
        want = model.s_lens_footprint(x @ M, mean_e, **probes)
        swapped = model.s_lens_footprint(x @ M.T, mean_e, **probes)
        np.testing.assert_allclose(got["probe_scores"], want["probe_scores"], rtol=1e-4, atol=1e-5)
        assert not np.allclose(got["probe_scores"], swapped["probe_scores"], rtol=1e-2)

    other = tmp_path / "other.safetensors"
    rslens_bundle.save_rs_lenses(other, random_lenses(2, 2 * d, 4))
    with pytest.raises(ValueError, match="d_model"):
        melatonin.LensBundle(other).lens_matrix(model, "r_write", "mid", 0)
