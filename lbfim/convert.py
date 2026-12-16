"""Convert the mlx-lm Qwen2 model: Linear layers to LittleBit, embedding to 4-bit."""

import zlib

import mlx.core as mx
import mlx.nn as nn

from lbfim.littlebit import LittleBitLinear, itq_fallbacks, reset_itq_fallbacks, split_dim_for

ATTN_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_NAMES = ("gate_proj", "up_proj", "down_proj")
BRANCH_NAMES = ("U", "V", "u1", "u2", "v1", "v2")


def _seed(name):
    return zlib.crc32(name.encode()) & 0x7FFFFFFF


def _convert_linear(linear, eff_bit, name):
    bias = linear.bias if "bias" in linear else None
    layer = LittleBitLinear.from_dense(linear.weight, bias, eff_bit, seed=_seed(name))
    mx.eval(layer.parameters())
    return layer


def _empty_linear(linear, eff_bit):
    out_f, in_f = linear.weight.shape
    split = split_dim_for(in_f, out_f, eff_bit)
    return LittleBitLinear(in_f, out_f, split, bias="bias" in linear)


def convert_model(model, eff_bit, init=True):
    """Replace the decoder linears with LittleBitLinear and the embedding with a 4-bit one. Works in place.

    With init=False, the LittleBit layers get the correct shapes but no SVD
    initialization. Use it when a checkpoint supplies the weights.
    """
    for i, layer in enumerate(model.model.layers):
        reset_itq_fallbacks()
        for parent, names in ((layer.self_attn, ATTN_NAMES), (layer.mlp, MLP_NAMES)):
            for name in names:
                linear = getattr(parent, name)
                if init:
                    new = _convert_linear(linear, eff_bit, f"layers.{i}.{name}")
                else:
                    new = _empty_linear(linear, eff_bit)
                setattr(parent, name, new)
        if init:
            print(f"layer {i}: itq fallbacks {itq_fallbacks()}", flush=True)
        mx.clear_cache()
    embed = model.model.embed_tokens
    model.model.embed_tokens = nn.QuantizedEmbedding.from_embedding(embed, group_size=64, bits=4)
    mx.eval(model.model.embed_tokens.parameters())
    return model


def freeze_non_littlebit(model):
    """Freeze everything, then unfreeze the LittleBit layers (their parameters and biases)."""
    model.freeze()
    for _, module in model.named_modules():
        if isinstance(module, LittleBitLinear):
            module.unfreeze(recurse=False)


def _layer_bits(layer):
    """Sign bits (1 bit each) plus fp16 scale bits (16 bits each). The bias is not counted."""
    bits = 0
    for sfx in ("", "_R") if layer.residual else ("",):
        for name in BRANCH_NAMES:
            size = getattr(layer, name + sfx).size
            bits += size if name in ("U", "V") else 16 * size
    return bits


def littlebit_bits(model):
    """Real bit count per LittleBit layer, keyed by layer name, plus a 'total' key."""
    result = {}
    for name, module in model.named_modules():
        if isinstance(module, LittleBitLinear):
            result[name] = _layer_bits(module)
    result["total"] = sum(result.values())
    return result
