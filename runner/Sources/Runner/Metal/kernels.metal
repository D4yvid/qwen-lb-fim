// Metal kernels of the lbfim runner.
//
// Activations between kernels are fp16. Sums use fp32. The residual stream is fp32.
// The Swift wrappers are in Kernels.swift. They set the grid and the threadgroup sizes.

#include <metal_stdlib>
using namespace metal;

// The number of rows (one simdgroup each) in one threadgroup of the row kernels.
constant constexpr uint ROWS_PER_TG = 8;
// The number of simdgroups in one threadgroup of the attention kernel.
constant constexpr uint ATTN_SG = 4;
// The maximum head_dim of the attention kernel (4 values for each lane).
constant constexpr uint ATTN_MAX_DIM = 128;
// A finite "minus infinity". Fast math does not keep real infinities.
constant constexpr float NEG_BIG = -1e30f;

// out[t, r] = post[r] * sum_c sign(r, c) * x[t, c] * pre[c]
//
// signs: packed rows of ceil(cols/32) words. Bit (c mod 32) of word (c div 32) is 1 for -1.
// One simdgroup computes one output row of one token. Lane l reads column 32*w + l,
// so the 32 lanes read one sign word and 32 adjacent inputs. The sign bit flips the
// sign bit of the input (XOR). There is no multiply by a weight.
kernel void binary_matmul(
    device const uint* signs [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device const half* pre [[buffer(2)]],
    device const half* post [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& cols [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint row = tg.x * ROWS_PER_TG + sg;
    if (row >= rows) return;
    uint t = tg.y;
    uint words = (cols + 31) / 32;
    device const uint* srow = signs + row * words;
    device const half* xt = x + t * cols;
    float acc = 0.0f;
    for (uint w = 0; w < words; w++) {
        uint c = w * 32 + lane;
        if (c < cols) {
            float v = float(xt[c]) * float(pre[c]);
            uint flip = ((srow[w] >> lane) & 1u) << 31;
            acc += as_type<float>(as_type<uint>(v) ^ flip);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) out[t * rows + row] = half(acc * float(post[row]));
}

// out[t, i] = x[t, i] / sqrt(mean(x[t]^2) + eps) * weight[i]. x is fp32, out is fp16.
// One threadgroup for each token.
kernel void rms_norm(
    device const float* x [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgsize [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32];
    device const float* xt = x + t * dim;
    float s = 0.0f;
    for (uint i = tid; i < dim; i += tgsize) s += xt[i] * xt[i];
    s = simd_sum(s);
    if (lane == 0) partial[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        s = simd_sum(lane < nsg ? partial[lane] : 0.0f);
        if (lane == 0) partial[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = rsqrt(partial[0] / float(dim) + eps);
    for (uint i = tid; i < dim; i += tgsize) out[t * dim + i] = half(xt[i] * r * float(weight[i]));
}

// Non-traditional rotary embedding, in place. x is (tokens, heads, head_dim).
// Value i of the first half and value i of the second half turn by pos * theta^(-2i/head_dim).
// Grid: (head_dim/2, heads, tokens).
kernel void rope(
    device half* x [[buffer(0)]],
    device const int* positions [[buffer(1)]],
    constant uint& heads [[buffer(2)]],
    constant uint& head_dim [[buffer(3)]],
    constant float& theta [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]) {
    uint i = gid.x, h = gid.y, t = gid.z;
    uint half_dim = head_dim / 2;
    float inv_freq = exp2(-(float(2 * i) / float(head_dim)) * log2(theta));
    float a = float(positions[t]) * inv_freq;
    float c = precise::cos(a), s = precise::sin(a);
    device half* p = x + (t * heads + h) * head_dim;
    float x1 = float(p[i]), x2 = float(p[i + half_dim]);
    p[i] = half(x1 * c - x2 * s);
    p[i + half_dim] = half(x1 * s + x2 * c);
}

// out[i] = silu(gate[i]) * up[i].
// The sigmoid is the stable form of MLX: exp gets -|g| only, so it never overflows,
// and a large negative gate gives -0, not NaN, under fast math.
kernel void silu_mul(
    device const half* gate [[buffer(0)]],
    device const half* up [[buffer(1)]],
    device half* out [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    float g = float(gate[i]);
    float y = 1.0f / (1.0f + exp(-abs(g)));
    float sig = g < 0.0f ? 1.0f - y : y;
    out[i] = half(g * sig * float(up[i]));
}

// Rows of the MLX 4-bit embedding, dequantized to fp32: out[t, i] = q * scale + bias.
// Value k of a word is bits 4k to 4k+3. Grid: (dim, count).
kernel void embed_rows(
    device const uint* weight [[buffer(0)]],
    device const half* scales [[buffer(1)]],
    device const half* biases [[buffer(2)]],
    device const int* ids [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant uint& group_size [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x, t = gid.y;
    uint row = uint(ids[t]);
    uint q = (weight[row * (dim / 8) + i / 8] >> (4 * (i % 8))) & 0xFu;
    uint g = row * (dim / group_size) + i / group_size;
    out[t * dim + i] = float(q) * float(scales[g]) + float(biases[g]);
}

// out[r] = sum_c dequant(weight[r, c]) * x[c], for the MLX 4-bit weight. out is fp32.
// One simdgroup for each row. Each lane takes whole words (8 values).
kernel void q4_matvec(
    device const uint* weight [[buffer(0)]],
    device const half* scales [[buffer(1)]],
    device const half* biases [[buffer(2)]],
    device const half* x [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& cols [[buffer(6)]],
    constant uint& group_size [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint row = tg * ROWS_PER_TG + sg;
    if (row >= rows) return;
    uint words = cols / 8;
    uint groups = cols / group_size;
    device const uint* wrow = weight + row * words;
    float acc = 0.0f;
    for (uint w = lane; w < words; w += 32) {
        uint bits = wrow[w];
        uint g = row * groups + (w * 8) / group_size;
        float s = float(scales[g]), b = float(biases[g]);
        float qx = 0.0f, sx = 0.0f;
        for (uint k = 0; k < 8; k++) {
            float xv = float(x[w * 8 + k]);
            qx += float((bits >> (4 * k)) & 0xFu) * xv;
            sx += xv;
        }
        acc += s * qx + b * sx;
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row] = acc;
}

// MLX affine 8-bit quantization of rows of 64 values (one group per row).
// The rule is a copy of affine_quantize in mlx/backend/metal/kernels/quantized.h.
// One simdgroup for each row. Each lane holds 2 values.
kernel void kv_quantize(
    device const half* x [[buffer(0)]],
    device uchar* out_q [[buffer(1)]],
    device half* out_scale [[buffer(2)]],
    device half* out_bias [[buffer(3)]],
    constant uint& n_rows [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr float eps = 1e-7f;
    constexpr float n_bins = 255.0f;
    uint row = tg * ROWS_PER_TG + sg;
    if (row >= n_rows) return;
    uint i0 = row * 64 + lane * 2;
    float w0 = float(x[i0]), w1 = float(x[i0 + 1]);
    float w_min = simd_min(min(w0, w1));
    float w_max = simd_max(max(w0, w1));
    float scale = max((w_max - w_min) / n_bins, eps);
    bool side = abs(w_min) > abs(w_max);
    scale = side ? scale : -scale;
    float edge = side ? w_min : w_max;
    float q0 = round(edge / scale);
    bool at_zero = q0 == 0.0f;
    scale = at_zero ? scale : edge / q0;
    float bias = at_zero ? 0.0f : edge;
    if (lane == 0) {
        out_scale[row] = half(scale);
        out_bias[row] = half(bias);
    }
    out_q[i0] = uchar(clamp(round((w0 - bias) / scale), 0.0f, n_bins));
    out_q[i0 + 1] = uchar(clamp(round((w1 - bias) / scale), 0.0f, n_bins));
}

// Readers of one KV cache value. The cache layout is (key, kv_head, head_dim).
struct KVHalf {
    device const half* data;
    float load(uint row, uint d, uint head_dim) const { return float(data[row * head_dim + d]); }
};

struct KVByte {
    device const uchar* data;
    device const half* scales;
    device const half* biases;
    float load(uint row, uint d, uint head_dim) const {
        return float(data[row * head_dim + d]) * float(scales[row]) + float(biases[row]);
    }
};

// Causal attention with grouped KV heads and scale 1/sqrt(head_dim).
// q and out are (tokens, heads, head_dim). Query t sees keys 0..positions[t].
// One threadgroup for each (head, token). Each simdgroup takes every ATTN_SG-th key
// and keeps an online softmax (max, sum, weighted values). The simdgroups then merge.
// No score matrix is stored.
template <typename KV>
void attention_impl(
    device const half* q, KV k, KV v, device const int* positions, device half* out,
    uint n_heads, uint n_kv, uint head_dim, uint2 tg, uint sg, uint lane,
    threadgroup float* sm, threadgroup float* sl, threadgroup float* sacc) {
    uint h = tg.x, t = tg.y;
    uint n_keys = uint(positions[t]) + 1;
    uint g = h / (n_heads / n_kv);
    uint per_lane = head_dim / 32;
    float scale = rsqrt(float(head_dim));
    float qv[4], acc[4];
    for (uint j = 0; j < per_lane; j++) {
        qv[j] = float(q[(t * n_heads + h) * head_dim + lane + 32 * j]) * scale;
        acc[j] = 0.0f;
    }
    float m = NEG_BIG, l = 0.0f;
    for (uint key = sg; key < n_keys; key += ATTN_SG) {
        uint row = key * n_kv + g;
        float dot = 0.0f;
        for (uint j = 0; j < per_lane; j++) dot += qv[j] * k.load(row, lane + 32 * j, head_dim);
        dot = simd_sum(dot);
        float m_new = max(m, dot);
        float corr = exp(m - m_new);
        float p = exp(dot - m_new);
        l = l * corr + p;
        for (uint j = 0; j < per_lane; j++) acc[j] = acc[j] * corr + p * v.load(row, lane + 32 * j, head_dim);
        m = m_new;
    }
    if (lane == 0) {
        sm[sg] = m;
        sl[sg] = l;
    }
    for (uint j = 0; j < per_lane; j++) sacc[sg * ATTN_MAX_DIM + lane + 32 * j] = acc[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float m_all = NEG_BIG;
    for (uint i = 0; i < ATTN_SG; i++) m_all = max(m_all, sm[i]);
    float l_all = 0.0f, w[ATTN_SG];
    for (uint i = 0; i < ATTN_SG; i++) {
        w[i] = exp(sm[i] - m_all);
        l_all += sl[i] * w[i];
    }
    for (uint j = 0; j < per_lane; j++) {
        uint d = lane + 32 * j;
        float o = 0.0f;
        for (uint i = 0; i < ATTN_SG; i++) o += sacc[i * ATTN_MAX_DIM + d] * w[i];
        out[(t * n_heads + h) * head_dim + d] = half(o / l_all);
    }
}

kernel void attention_f16(
    device const half* q [[buffer(0)]],
    device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]],
    device const int* positions [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant uint& n_heads [[buffer(5)]],
    constant uint& n_kv [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[ATTN_SG], sl[ATTN_SG], sacc[ATTN_SG * ATTN_MAX_DIM];
    attention_impl(q, KVHalf{k}, KVHalf{v}, positions, out, n_heads, n_kv, head_dim, tg, sg, lane, sm, sl, sacc);
}

kernel void attention_kv8(
    device const half* q [[buffer(0)]],
    device const uchar* k [[buffer(1)]],
    device const half* k_scales [[buffer(2)]],
    device const half* k_biases [[buffer(3)]],
    device const uchar* v [[buffer(4)]],
    device const half* v_scales [[buffer(5)]],
    device const half* v_biases [[buffer(6)]],
    device const int* positions [[buffer(7)]],
    device half* out [[buffer(8)]],
    constant uint& n_heads [[buffer(9)]],
    constant uint& n_kv [[buffer(10)]],
    constant uint& head_dim [[buffer(11)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[ATTN_SG], sl[ATTN_SG], sacc[ATTN_SG * ATTN_MAX_DIM];
    attention_impl(q, KVByte{k, k_scales, k_biases}, KVByte{v, v_scales, v_biases}, positions, out,
                   n_heads, n_kv, head_dim, tg, sg, lane, sm, sl, sacc);
}

// out[t, i] = a[t, i] + b[t, i] + bias[i]. All fp16, the sum is fp32.
// This adds the main branch, the residual branch and the bias of a LittleBit linear.
// When has_bias is 0, the kernel does not read bias. Grid: (dim, tokens).
kernel void add_branches(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device const half* bias [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant uint& has_bias [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x, j = gid.y * dim + gid.x;
    float s = float(a[j]) + float(b[j]);
    if (has_bias != 0) s += float(bias[i]);
    out[j] = half(s);
}

// h[i] += y[i]. h is the fp32 residual stream, y is fp16.
kernel void add_residual(
    device float* h [[buffer(0)]],
    device const half* y [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    h[i] += float(y[i]);
}
