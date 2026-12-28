# melatonin

A WebGPU interpretability engine: open-weight language models on the GPU, in the browser and natively. Every site
inside every block can be read and written at runtime.

Public MIT library (`stdlogits/melatonin`, pre-1.0). [DESIGN.md](DESIGN.md) and [AGENTS.md](AGENTS.md) describe the
architecture, site vocabulary, and hook API.

## Lens bundles

`LensBundle` reads the `stdlogits.lens.v1` safetensors bundles that `rslens` writes and applies its Canonical Readout
Law on the CPU: the stored lenses are raw, and the law conditions or converts them at read time.

```python
bundle = melatonin.LensBundle("lens.safetensors")
gram = bundle.readout_gram(unembedding)            # [V, d]; embed_gram(embedding) for s_write
M = bundle.r_read("mid", 12, gram)                 # [d, d]; a covector c reads as c @ M.T
lens = bundle.lens_matrix(model, "r_write", "mid", 12)   # resident LensMatrix for lens_read_layers
```

| Matrix | Input | Read as | Then |
|---|---|---|---|
| `r_write` | a vector: residual, neuron or head write | `x @ M.T` | final norm, unembedding |
| `r_read` | a covector: a unit's read direction | `x @ M.T` | final norm, unembedding |
| `s_read` | a covector | `x @ M` | embedding |
| `s_write` | a vector | `x @ M` | embedding |

Points are `in` (attention input), `mid` (MLP input) and `out` (after the MLP). The JS class is `LensBundle`
(`rWrite`, `rRead`, `sRead`, `sWrite`, `lensMatrix`). BAR bundles and bundles fitted in a subspace (`basis`) are
refused.

Built by Standard Logits.
