# LBF file format

An `.lbf` file holds one LittleBit model for the Swift runner. The runner maps the file into memory with `mmap`. The Python writer is `lbfim/export.py`. The Python reader is `lbfim/lbf_reader.py`.

All integers and floats are little endian.

## Layout

| Bytes | Content |
|---|---|
| 0 to 7 | Magic: `4C 42 46 49 4D 00 00 01` (`LBFIM\0\0\1`) |
| 8 to 15 | Header length H (uint64) |
| 16 to 16+H | Header: UTF-8 JSON. Trailing spaces pad it. |
| after the header | Tensor data |

The first tensor starts at a multiple of 256 bytes. Each tensor offset is a multiple of 256 bytes. Offsets count from the start of the file. The space between tensors is zero. The file size is a multiple of 256.

## Header

```json
{"config": {...}, "tensors": {"name": {"dtype": "u32", "shape": [rows, words], "offset": 256, "nbytes": 1234, "cols": 896}}}
```

Tensor fields:

- `dtype` is `u32`, `f16` or `u8`. The writer uses `u32` and `f16` only.
- `shape` is the stored shape, in row-major order.
- `offset` and `nbytes` give the byte range of the data.
- `cols` is present on packed sign tensors only. It is the number of sign columns before packing.

## Config

- `format_version`: 1.
- `model_args`: `hidden_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `intermediate_size`, `rope_theta`, `rope_traditional`, `rope_scaling`, `rms_norm_eps`, `vocab_size`, `max_position_embeddings`, `tie_word_embeddings`.
- `eff_bit`: the bit target of the run.
- `split_dims`: split dimension of each LittleBit layer. The key is the layer name, for example `model.layers.0.self_attn.q_proj`.
- `embedding`: `bits` (4) and `group_size` (64).
- `fim_tokens`: token ids `rep`, `sep`, `pre`, `suf`, `mid`, `eot`. They are `<|repo_name|>`, `<|file_sep|>`, `<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>` and `<|endoftext|>`.
- `git_commit`: the commit of the training code.

The tied embedding is also the output head. The file has no `lm_head` tensor.

## Tensors

Tensor names are the MLX parameter names.

### LittleBit layers

Each layer `P` is one of `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` or `down_proj`. It has a main branch (no suffix) and a residual branch (suffix `_R`). `P` has `in` input features, `out` output features and split dimension `s`.

| Tensor | dtype | Stored shape | Meaning |
|---|---|---|---|
| `P.U`, `P.U_R` | u32 | [out, ceil(s/32)] | Signs of U, `cols` = s |
| `P.V`, `P.V_R` | u32 | [s, ceil(in/32)] | Signs of V, `cols` = in |
| `P.u1`, `P.u1_R` | f16 | [out] | Output scale |
| `P.u2`, `P.u2_R` | f16 | [s] | Middle scale |
| `P.v1`, `P.v1_R` | f16 | [s] | Middle scale |
| `P.v2`, `P.v2_R` | f16 | [in] | Input scale |
| `P.bias` | f16 | [out] | Bias. Only q, k and v have one. |

Sign packing is the same as `binary_packer.py` of the LittleBit reference:

- Each row is packed alone, into `ceil(cols/32)` words.
- Column j is bit (j mod 32) of word (j div 32). Bit 0 is the least significant bit.
- Bit 0 means +1. Bit 1 means -1. A zero value counts as +1.
- Padding bits in the last word of a row are 0.

The forward pass of one layer is:

```
branch(x) = ((((x * v2) @ V.T) * (v1 * u2)) @ U.T) * u1
y = branch(x) + branch_R(x) + bias
```

`V` and `U` hold the unpacked values of -1 and +1.

### Other tensors

| Tensor | dtype | Shape |
|---|---|---|
| `model.embed_tokens.weight` | u32 | [vocab, hidden/8] |
| `model.embed_tokens.scales` | f16 | [vocab, hidden/64] |
| `model.embed_tokens.biases` | f16 | [vocab, hidden/64] |
| `model.layers.N.input_layernorm.weight` | f16 | [hidden] |
| `model.layers.N.post_attention_layernorm.weight` | f16 | [hidden] |
| `model.norm.weight` | f16 | [hidden] |

The embedding is the MLX 4-bit format with group size 64. Each u32 word holds 8 values. Value k of a word is bits 4k to 4k+3, so the first value is the least significant nibble. A group of 64 consecutive values in a row shares one scale and one bias. The dequantized value is `q * scale + bias`.

## Reading in Python

```python
from lbfim.lbf_reader import read_lbf, unpack_signs
config, tensors = read_lbf("model.lbf")   # tensors are np.memmap views
U = unpack_signs(tensors["model.layers.0.mlp.up_proj.U"], cols=...)
```

`tests/test_export.py` has a numpy forward pass of one decoder block. It uses only the file content. Use it as a reference for the runner.
