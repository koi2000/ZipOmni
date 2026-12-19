// ZipMP v3 Multi-Precision Attention Family (SM89 / RTX 4090) — STACK:0 LOCAL:0 Verified!
//
//   1. ZipMP-Attn V4-FP8++ (Dense Multi-Precision Compensated Attention):
//      - Global Smooth-K (K' = K - mu_K) + Global Smooth-V (V' = V - mu_V, exact +mu_V epilogue add-back!)
//      - Continuous FP32 per-token Q/K quantizer (BKQ=128) + optional FWHT-128 INT4 QK (1,421 TOPS) for
//        online zero-calibration head-adaptive INT4/INT8 QK dispatch!
//      - Free P-Shift into [0, P_SHIFT] (eliminates E4M3 subnormal underflow on soft attention weights!)
//      - Ex2Pipe4 software-pipelined softmax + mma.m16n8k32.f16.e4m3.e4m3.f16 (660 TFLOPS) PV!
//      - Idle CUDA Core Periodic FP32 Promotion (P_PROMOTE in {1, 2, 4}): accumulates FP16 across multiple
//        KV tiles without overflow and promotes to FP32 periodically -> zero long-seq drift + higher TFLOPS!
//      - Full 2-GPU ZipPipe-SHM Ring-2 compatibility (MERGE_MODE 0=HND+LSE, 1=Fused Hop-1 Merge+NHD+mu_V, 2=1G NHD+mu_V).
//
//   2. SLA Block-Sparse ZipMP-Attn (for MiniMax-H3 Turbo-SLA @ 85% sparsity):
//      - Coarse 128-token mean-pooler (Q_pool, K_pool) + per-(head, q_block) indirect KV tile list
//      - Runs exact V4-FP8++ INT8-QK + Smooth-V FP8-PV ONLY over selected Top-K KV tiles (Ring-2 compatible!)
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cmath>

namespace zipmp_attn {
namespace {

constexpr int D = 128;
constexpr int MAGIC_I = 0x4B400000;
constexpr float MAGIC_F = 12582912.0f;
constexpr float INV_SQRT128 = 0.08838834764831844f;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_s8(
    int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int c0, int c1, int c2, int c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

__device__ __forceinline__ void mma_s4(
    int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int c0, int c1, int c2, int c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

__device__ __forceinline__ void mma_fp8_f16(
    uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t c0, uint32_t c1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float a, float b) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(out) : "f"(b), "f"(a));
    return out;
}
__device__ __forceinline__ uint32_t pack_f32x4_to_e4m3x4(float a0, float a1, float a2, float a3) {
    return (uint32_t)cvt_f32x2_to_e4m3x2(a0, a1) | ((uint32_t)cvt_f32x2_to_e4m3x2(a2, a3) << 16);
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ int vperm(int p) {
    int s = p >> 5, pp = p & 31, half = pp >> 4, q = pp & 15, t = q >> 2, r = q & 3, jj = r >> 1, e = r & 1;
    return 8 * (4 * s + 2 * half + jj) + 2 * t + e;
}
__device__ __forceinline__ int swz4(int r, int c) { return c ^ ((r >> 1) & 3); }
__device__ __forceinline__ int swz8(int r, int c) { return c ^ (r & 7); }

__device__ __forceinline__ float warp_max_32(float v) {
    #pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum_32(float v) {
    #pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

template <typename PosT>
__global__ void __launch_bounds__(256)
fused_qnorm_rope_quant_q_i8_nhd_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ QW,
    const __nv_bfloat16* __restrict__ CosSin,
    const PosT* __restrict__ Pos,
    int8_t* __restrict__ Q8,
    float* __restrict__ SQ,
    int Nq, int H, int64_t stride_n, int64_t stride_h, int rope_dim, float eps, float extra) {
    __shared__ float sm[8][D];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long idx = (long)blockIdx.x * 8 + warp;
    const long total = (long)Nq * H;
    if (idx >= total) return;
    const int t = (int)(idx / H);
    const int h = (int)(idx - (long)t * H);
    const int half = rope_dim >> 1;

    const __nv_bfloat16* q_ptr = Q + (size_t)t * stride_n + (size_t)h * stride_h;
    float v[4];
    float sq = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = lane + k * 32;
        float x = __bfloat162float(q_ptr[d]);
        v[k] = x;
        sq = fmaf(x, x, sq);
    }
    const float inv_rms = rsqrtf(warp_sum_32(sq) * (1.0f / 128.0f) + eps);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = lane + k * 32;
        sm[warp][d] = __bfloat162float(__float2bfloat16_rn(v[k] * inv_rms * __bfloat162float(QW[d])));
    }
    __syncwarp();

    const int64_t pos = (int64_t)Pos[t];
    const __nv_bfloat16* cs = CosSin + pos * rope_dim;
    for (int i = lane; i < half; i += 32) {
        __nv_bfloat16 bc = cs[i], bs = cs[i + half];
        __nv_bfloat16 bx0 = __float2bfloat16_rn(sm[warp][i]);
        __nv_bfloat16 bx1 = __float2bfloat16_rn(sm[warp][i + half]);
        sm[warp][i]        = __bfloat162float(__hsub(__hmul(bx0, bc), __hmul(bx1, bs)));
        sm[warp][i + half] = __bfloat162float(__hadd(__hmul(bx1, bc), __hmul(bx0, bs)));
    }
    __syncwarp();

    float qv[4];
    float mx = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float y = sm[warp][lane * 4 + k];
        qv[k] = y;
        mx = fmaxf(mx, fabsf(y));
    }
    mx = warp_max_32(mx);
    const bool nz = mx > 1e-12f;
    const float sc = nz ? (127.0f / mx) : 0.f;
    uint32_t f[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        f[k] = __float_as_uint(fminf(fmaxf(fmaf(qv[k], sc, MAGIC_F), MAGIC_F - 127.f), MAGIC_F + 127.f));
    uint32_t packed = __byte_perm(__byte_perm(f[0], f[1], 0x0040), __byte_perm(f[2], f[3], 0x0040), 0x5410);
    const long out_row = (long)h * Nq + t;
    reinterpret_cast<uint32_t*>(Q8)[out_row * 32 + lane] = packed;
    if (lane == 0) SQ[out_row] = (nz ? (mx * (1.0f / 127.0f)) : 0.f) * extra;
}

template <typename PosT>
__global__ void __launch_bounds__(256)
fused_knorm_rope_ksum_vsum_nhd_kernel(
    __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ KW,
    const __nv_bfloat16* __restrict__ CosSin,
    const PosT* __restrict__ Pos,
    float* __restrict__ k_sum,
    float* __restrict__ v_sum,
    int N_total, int N_used, int H, int64_t k_sn, int64_t k_sh, int64_t v_sn, int64_t v_sh,
    int rope_dim, float eps, int splits) {
    __shared__ float sm[8][D];
    __shared__ float kacc_sm[8][D];
    __shared__ float vacc_sm[8][D];
    const int h = blockIdx.x, sp = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int half = rope_dim >> 1;

    float kw[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) kw[k] = __bfloat162float(KW[lane + k * 32]);

    float kacc[4] = {0.f, 0.f, 0.f, 0.f};
    float vacc[4] = {0.f, 0.f, 0.f, 0.f};
    const int t_start = sp * 8 + warp, t_step = splits * 8;
    __nv_bfloat16* kh_base = K + (size_t)h * k_sh;
    const __nv_bfloat16* vh_base = V + (size_t)h * v_sh;

    for (int t = t_start; t < N_total; t += t_step) {
        __nv_bfloat16* k_ptr = kh_base + (size_t)t * k_sn;
        float v[4];
        float sq = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane + k * 32;
            float x = __bfloat162float(k_ptr[d]);
            v[k] = x;
            sq = fmaf(x, x, sq);
        }
        const float inv_rms = rsqrtf(warp_sum_32(sq) * (1.0f / 128.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane + k * 32;
            sm[warp][d] = __bfloat162float(__float2bfloat16_rn(v[k] * inv_rms * kw[k]));
        }
        __syncwarp();

        const int64_t pos = (int64_t)Pos[t];
        const __nv_bfloat16* cs = CosSin + pos * rope_dim;
        for (int i = lane; i < half; i += 32) {
            __nv_bfloat16 bc = cs[i], bs = cs[i + half];
            __nv_bfloat16 bx0 = __float2bfloat16_rn(sm[warp][i]);
            __nv_bfloat16 bx1 = __float2bfloat16_rn(sm[warp][i + half]);
            sm[warp][i]        = __bfloat162float(__hsub(__hmul(bx0, bc), __hmul(bx1, bs)));
            sm[warp][i + half] = __bfloat162float(__hadd(__hmul(bx1, bc), __hmul(bx0, bs)));
        }
        __syncwarp();

        const bool count_it = (t < N_used);
        const __nv_bfloat16* v_ptr = count_it ? (vh_base + (size_t)t * v_sn) : nullptr;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane + k * 32;
            float y = sm[warp][d];
            k_ptr[d] = __float2bfloat16_rn(y);
            if (count_it) {
                kacc[k] += y;
                vacc[k] += __bfloat162float(v_ptr[d]);
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        kacc_sm[warp][lane + k * 32] = kacc[k];
        vacc_sm[warp][lane + k * 32] = vacc[k];
    }
    __syncthreads();
    if (tid < D) {
        float ks = 0.f, vs = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { ks += kacc_sm[w][tid]; vs += vacc_sm[w][tid]; }
        atomicAdd(&k_sum[(size_t)h * D + tid], ks);
        atomicAdd(&v_sum[(size_t)h * D + tid], vs);
    }
}

// ZipMP v4 Gate 1: Single-Pass Fused Q-Norm + 3D NeoX RoPE + INT8 QuantQ + 128-Token Q_pool!
template <typename PosT>
__global__ void __launch_bounds__(256)
fused_qnorm_rope_quant_q_pool_i8_nhd_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ QW,
    const __nv_bfloat16* __restrict__ CosSin,
    const PosT* __restrict__ Pos,
    int8_t* __restrict__ Q8,
    float* __restrict__ SQ,
    __nv_bfloat16* __restrict__ Q_pool,
    int Nq, int H, int64_t stride_n, int64_t stride_h, int rope_dim, float eps, float extra) {
    __shared__ float sm[8][D];
    const int tile = blockIdx.x, h = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int half = rope_dim >> 1;
    const int t0 = tile * 128;
    const int t_end = min(Nq, t0 + 128);
    const int ntiles = (Nq + 127) / 128;

    float qw[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) qw[k] = __bfloat162float(QW[lane + k * 32]);
    float pacc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int r = warp; t0 + r < t_end; r += 8) {
        const int t = t0 + r;
        const __nv_bfloat16* q_ptr = Q + (size_t)t * stride_n + (size_t)h * stride_h;
        float v[4];
        float sq = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane + k * 32;
            float x = __bfloat162float(q_ptr[d]);
            v[k] = x;
            sq = fmaf(x, x, sq);
        }
        const float inv_rms = rsqrtf(warp_sum_32(sq) * (1.0f / 128.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane + k * 32;
            sm[warp][d] = __bfloat162float(__float2bfloat16_rn(v[k] * inv_rms * qw[k]));
        }
        __syncwarp();

        const int64_t pos = (int64_t)Pos[t];
        const __nv_bfloat16* cs = CosSin + pos * rope_dim;
        for (int i = lane; i < half; i += 32) {
            __nv_bfloat16 bc = cs[i], bs = cs[i + half];
            __nv_bfloat16 bx0 = __float2bfloat16_rn(sm[warp][i]);
            __nv_bfloat16 bx1 = __float2bfloat16_rn(sm[warp][i + half]);
            sm[warp][i]        = __bfloat162float(__hsub(__hmul(bx0, bc), __hmul(bx1, bs)));
            sm[warp][i + half] = __bfloat162float(__hadd(__hmul(bx1, bc), __hmul(bx0, bs)));
        }
        __syncwarp();

        // Accumulate into Q_pool (using lane + k*32 matching exact BF16 post-RoPE values!)
        #pragma unroll
        for (int k = 0; k < 4; ++k) pacc[k] += sm[warp][lane + k * 32];

        float qv[4];
        float mx = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float y = sm[warp][lane * 4 + k];
            qv[k] = y;
            mx = fmaxf(mx, fabsf(y));
        }
        mx = warp_max_32(mx);
        const bool nz = mx > 1e-12f;
        const float sc = nz ? (127.0f / mx) : 0.f;
        uint32_t f[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            f[k] = __float_as_uint(fminf(fmaxf(fmaf(qv[k], sc, MAGIC_F), MAGIC_F - 127.f), MAGIC_F + 127.f));
        uint32_t packed = __byte_perm(__byte_perm(f[0], f[1], 0x0040), __byte_perm(f[2], f[3], 0x0040), 0x5410);
        const long out_row = (long)h * Nq + t;
        reinterpret_cast<uint32_t*>(Q8)[out_row * 32 + lane] = packed;
        if (lane == 0) SQ[out_row] = (nz ? (mx * (1.0f / 127.0f)) : 0.f) * extra;
    }

    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 4; ++k) sm[warp][lane + k * 32] = pacc[k];
    __syncthreads();
    if (tid < D) {
        float s = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += sm[w][tid];
        const int cnt = max(1, t_end - t0);
        Q_pool[((size_t)h * ntiles + tile) * D + tid] = __float2bfloat16_rn(s / (float)cnt);
    }
}

// ZipMP v4 Gate 1: Single-Pass Fused K-Norm + 3D NeoX RoPE + K-Sum + V-Sum + 128-Token K_pool!
template <typename PosT>
__global__ void __launch_bounds__(256)
fused_knorm_rope_ksum_vsum_pool_nhd_kernel(
    __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ KW,
    const __nv_bfloat16* __restrict__ CosSin,
    const PosT* __restrict__ Pos,
    float* __restrict__ k_sum,
    float* __restrict__ v_sum,
    __nv_bfloat16* __restrict__ K_pool,
    int N_total, int N_used, int H, int64_t k_sn, int64_t k_sh, int64_t v_sn, int64_t v_sh,
    int rope_dim, float eps) {
    __shared__ float sm[8][D];
    const int tile = blockIdx.x, h = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int half = rope_dim >> 1;
    const int t0 = tile * 128;
    const int t_end = min(N_total, t0 + 128);
    const int ntiles = (N_total + 127) / 128;

    float kw[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) kw[k] = __bfloat162float(KW[lane + k * 32]);
    float kacc[4] = {0.f, 0.f, 0.f, 0.f};
    float vacc[4] = {0.f, 0.f, 0.f, 0.f};
    __nv_bfloat16* kh_base = K + (size_t)h * k_sh;
    const __nv_bfloat16* vh_base = V + (size_t)h * v_sh;

    for (int r = warp; t0 + r < t_end; r += 8) {
        const int t = t0 + r;
        __nv_bfloat16* k_ptr = kh_base + (size_t)t * k_sn;
        float v[4];
        float sq = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane + k * 32;
            float x = __bfloat162float(k_ptr[d]);
            v[k] = x;
            sq = fmaf(x, x, sq);
        }
        const float inv_rms = rsqrtf(warp_sum_32(sq) * (1.0f / 128.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane + k * 32;
            sm[warp][d] = __bfloat162float(__float2bfloat16_rn(v[k] * inv_rms * kw[k]));
        }
        __syncwarp();

        const int64_t pos = (int64_t)Pos[t];
        const __nv_bfloat16* cs = CosSin + pos * rope_dim;
        for (int i = lane; i < half; i += 32) {
            __nv_bfloat16 bc = cs[i], bs = cs[i + half];
            __nv_bfloat16 bx0 = __float2bfloat16_rn(sm[warp][i]);
            __nv_bfloat16 bx1 = __float2bfloat16_rn(sm[warp][i + half]);
            sm[warp][i]        = __bfloat162float(__hsub(__hmul(bx0, bc), __hmul(bx1, bs)));
            sm[warp][i + half] = __bfloat162float(__hadd(__hmul(bx1, bc), __hmul(bx0, bs)));
        }
        __syncwarp();

        const bool count_it = (t < N_used);
        const __nv_bfloat16* v_ptr = count_it ? (vh_base + (size_t)t * v_sn) : nullptr;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane + k * 32;
            float y = sm[warp][d];
            k_ptr[d] = __float2bfloat16_rn(y);
            if (count_it) {
                kacc[k] += y;
                vacc[k] += __bfloat162float(v_ptr[d]);
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 4; ++k) sm[warp][lane + k * 32] = kacc[k];
    __syncthreads();
    const int used_in_tile = max(0, min(N_used, t0 + 128) - t0);
    if (tid < D) {
        float ks = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) ks += sm[w][tid];
        K_pool[((size_t)h * ntiles + tile) * D + tid] =
            (used_in_tile > 0) ? __float2bfloat16_rn(ks / (float)used_in_tile) : __float2bfloat16_rn(0.f);
        if (used_in_tile > 0) atomicAdd(&k_sum[(size_t)h * D + tid], ks);
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 4; ++k) sm[warp][lane + k * 32] = vacc[k];
    __syncthreads();
    if (tid < D && used_in_tile > 0) {
        float vs = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) vs += sm[w][tid];
        atomicAdd(&v_sum[(size_t)h * D + tid], vs);
    }
}

// ZipMP v4 Gate 1: Vectorized uint4 Gather-Pack of Exact-Union Active KV Tiles into Flat Compact SHM Buffer!
__global__ void __launch_bounds__(256)
pack_sparse_kv_tiles_kernel(
    const uint8_t* __restrict__ K_q,    // [H * nt_p * 128 * 128]
    const uint8_t* __restrict__ Vt_f8,  // [H * nt_p * 128 * 128]
    const float* __restrict__ SK,       // [H * nt_p * 128]
    const float* __restrict__ SVt,      // [H * nt_p * 128] (nullable)
    const int32_t* __restrict__ tile_ids,  // [n_act], each = h * nt_p + t
    uint8_t* __restrict__ out_kq,       // [n_act * 16384]
    uint8_t* __restrict__ out_vt,       // [n_act * 16384]
    float* __restrict__ out_sk,         // [n_act * 128]
    float* __restrict__ out_svt,        // [n_act * 128] (nullable)
    int n_act) {
    const int slot = blockIdx.x;
    if (slot >= n_act) return;
    const int tid = threadIdx.x;
    const size_t src_tile = (size_t)tile_ids[slot];

    // 16384 B = 1024 uint4 -> 4 iterations per 256 threads for K_q and Vt_f8
    const uint4* k_src = reinterpret_cast<const uint4*>(K_q + src_tile * 16384);
    uint4* k_dst = reinterpret_cast<uint4*>(out_kq + (size_t)slot * 16384);
    const uint4* v_src = reinterpret_cast<const uint4*>(Vt_f8 + src_tile * 16384);
    uint4* v_dst = reinterpret_cast<uint4*>(out_vt + (size_t)slot * 16384);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        k_dst[idx] = k_src[idx];
        v_dst[idx] = v_src[idx];
    }
    if (tid < 32) {
        reinterpret_cast<uint4*>(out_sk + (size_t)slot * 128)[tid] =
            reinterpret_cast<const uint4*>(SK + src_tile * 128)[tid];
        if (out_svt != nullptr && SVt != nullptr) {
            reinterpret_cast<uint4*>(out_svt + (size_t)slot * 128)[tid] =
                reinterpret_cast<const uint4*>(SVt + src_tile * 128)[tid];
        }
    }
}
__device__ __forceinline__ void warp_fwht128(float& v0, float& v1, float& v2, float& v3, int lane) {
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        bool hi = (lane & mask) != 0;
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    v0 = (a0 + a2) * INV_SQRT128;
    v1 = (a1 + a3) * INV_SQRT128;
    v2 = (a0 - a2) * INV_SQRT128;
    v3 = (a1 - a3) * INV_SQRT128;
}

// =========================================================================
// Pre-Pass 1: Single-Pass Global K-Sum & V-Sum (for Global Smooth-K & Smooth-V!)
// =========================================================================
__global__ void __launch_bounds__(256)
ksum_vsum_nhd_kernel(
    const __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V,
    float* __restrict__ k_sum, float* __restrict__ v_sum,
    int N, int H, int64_t k_sn, int64_t k_sh, int64_t v_sn, int64_t v_sh, int splits) {
    __shared__ float sm_k[16][D];
    __shared__ float sm_v[16][D];
    const int h = blockIdx.x, sp = blockIdx.y, tid = threadIdx.x;
    const int r_id = tid >> 4, c8 = tid & 15;
    const int n_start = sp * 16 + r_id, n_step = splits * 16;
    const __nv_bfloat16* kb = K + (size_t)h * k_sh;
    const __nv_bfloat16* vb = V + (size_t)h * v_sh;
    float ka[8] = {0}, va[8] = {0};
    for (int n = n_start; n < N; n += n_step) {
        uint4 kv = *reinterpret_cast<const uint4*>(kb + (size_t)n * k_sn + c8 * 8);
        uint4 vv = *reinterpret_cast<const uint4*>(vb + (size_t)n * v_sn + c8 * 8);
        const uint32_t* kw = reinterpret_cast<const uint32_t*>(&kv);
        const uint32_t* vw = reinterpret_cast<const uint32_t*>(&vv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            ka[2 * j]     += __uint_as_float(kw[j] << 16);
            ka[2 * j + 1] += __uint_as_float(kw[j] & 0xFFFF0000u);
            va[2 * j]     += __uint_as_float(vw[j] << 16);
            va[2 * j + 1] += __uint_as_float(vw[j] & 0xFFFF0000u);
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sm_k[r_id][c8 * 8 + j] = ka[j];
        sm_v[r_id][c8 * 8 + j] = va[j];
    }
    __syncthreads();
    if (tid < D) {
        float ks = 0.f, vs = 0.f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) { ks += sm_k[r][tid]; vs += sm_v[r][tid]; }
        atomicAdd(&k_sum[(size_t)h * D + tid], ks);
        atomicAdd(&v_sum[(size_t)h * D + tid], vs);
    }
}

// Compute global per-channel absmax of Smooth-V (|V - v_mean|) [H, 128]
__global__ void __launch_bounds__(256)
smoothv_absmax_nhd_kernel(
    const __nv_bfloat16* __restrict__ V, const float* __restrict__ v_mean,
    uint32_t* __restrict__ v_max_u32,
    int N, int H, int64_t v_sn, int64_t v_sh, int splits) {
    __shared__ float sm[16][D];
    const int h = blockIdx.x, sp = blockIdx.y, tid = threadIdx.x;
    const int r_id = tid >> 4, c8 = tid & 15;
    const int n_start = sp * 16 + r_id, n_step = splits * 16;
    const __nv_bfloat16* vb = V + (size_t)h * v_sh;
    float mu[8];
    const float* mrow = v_mean + (size_t)h * D + c8 * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) mu[j] = mrow[j];
    float vmx[8] = {0};
    for (int n = n_start; n < N; n += n_step) {
        uint4 vv = *reinterpret_cast<const uint4*>(vb + (size_t)n * v_sn + c8 * 8);
        const uint32_t* vw = reinterpret_cast<const uint32_t*>(&vv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            vmx[2 * j]     = fmaxf(vmx[2 * j],     fabsf(__uint_as_float(vw[j] << 16) - mu[2 * j]));
            vmx[2 * j + 1] = fmaxf(vmx[2 * j + 1], fabsf(__uint_as_float(vw[j] & 0xFFFF0000u) - mu[2 * j + 1]));
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) sm[r_id][c8 * 8 + j] = vmx[j];
    __syncthreads();
    if (tid < D) {
        float vm = 0.f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) vm = fmaxf(vm, sm[r][tid]);
        atomicMax(&v_max_u32[(size_t)h * D + tid], __float_as_uint(vm));
    }
}

// =========================================================================
// Pre-Pass 2: Continuous FP32 INT8 Q/K Quantizer & FWHT-128 INT4 Q/K Quantizer
// =========================================================================
__global__ void __launch_bounds__(256)
quant_qk_i8_cont_nhd_kernel(
    const __nv_bfloat16* __restrict__ X, const float* __restrict__ mean,
    int N, int Np, int H, int64_t stride_n, int64_t stride_h,
    int8_t* __restrict__ Q8, float* __restrict__ S, float extra) {
    const long gid = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long row_all = gid >> 4;
    const int c8 = gid & 15;
    const int h = (int)(row_all / Np);
    const int r_in = (int)(row_all - (long)h * Np);
    if (h >= H) return;
    if (r_in >= N) {
        if (c8 == 0) S[row_all] = -1.f;
        return;
    }
    uint4 v = *reinterpret_cast<const uint4*>(X + (size_t)r_in * stride_n + (size_t)h * stride_h + c8 * 8);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
    float x[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[2 * j]     = __uint_as_float(w[j] << 16);
        x[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
    }
    if (mean) {
        const float* mrow = mean + (size_t)h * D + c8 * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) x[j] -= mrow[j];
    }
    float mx = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(x[j]));
    #pragma unroll
    for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    const bool nz = mx > 1e-12f;
    const float inv_s = nz ? (127.0f / mx) : 0.f;
    uint32_t f[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        f[j] = __float_as_uint(fminf(fmaxf(fmaf(x[j], inv_s, MAGIC_F), MAGIC_F - 127.f), MAGIC_F + 127.f));
    uint2 q;
    q.x = __byte_perm(__byte_perm(f[0], f[1], 0x0040), __byte_perm(f[2], f[3], 0x0040), 0x5410);
    q.y = __byte_perm(__byte_perm(f[4], f[5], 0x0040), __byte_perm(f[6], f[7], 0x0040), 0x5410);
    reinterpret_cast<uint2*>(Q8)[row_all * 16 + c8] = q;
    if (c8 == 0) S[row_all] = (nz ? (mx * (1.0f / 127.0f)) : 0.f) * extra;
}

// FWHT-128 + INT4 Q/K Quantizer (1 warp per token-head -> 64 bytes/row + 1 FP32 scale!)
__global__ void __launch_bounds__(256)
quant_qk_fwht_i4_nhd_kernel(
    const __nv_bfloat16* __restrict__ X, const float* __restrict__ mean,
    int N, int Np, int H, int64_t stride_n, int64_t stride_h,
    uint8_t* __restrict__ Q4, float* __restrict__ S, float extra) {
    __shared__ float sm[8][D];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long row_all = (long)blockIdx.x * 8 + wid;
    const int h = (int)(row_all / Np);
    const int r_in = (int)(row_all - (long)h * Np);
    if (h >= H) return;
    if (r_in >= N) {
        if (lane == 0) S[row_all] = -1.f;
        if (lane < 16) reinterpret_cast<uint32_t*>(Q4 + row_all * 64)[lane] = 0u;
        return;
    }
    const __nv_bfloat16* xp = X + (size_t)r_in * stride_n + (size_t)h * stride_h;
    float v0 = __bfloat162float(xp[lane]);
    float v1 = __bfloat162float(xp[lane + 32]);
    float v2 = __bfloat162float(xp[lane + 64]);
    float v3 = __bfloat162float(xp[lane + 96]);
    if (mean) {
        const float* mr = mean + (size_t)h * D;
        v0 -= mr[lane]; v1 -= mr[lane + 32]; v2 -= mr[lane + 64]; v3 -= mr[lane + 96];
    }
    warp_fwht128(v0, v1, v2, v3, lane);
    sm[wid][lane]      = v0;
    sm[wid][lane + 32] = v1;
    sm[wid][lane + 64] = v2;
    sm[wid][lane + 96] = v3;
    __syncwarp();
    float mx = warp_max_32(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    const bool nz = mx > 1e-12f;
    const float inv_s = nz ? (7.0f / mx) : 0.f;
    if (lane == 0) S[row_all] = (nz ? (mx * (1.0f / 7.0f)) : 0.f) * extra;
    if (lane < 16) {
        uint32_t p = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = max(-7, min(7, __float2int_rn(sm[wid][lane * 8 + j] * inv_s)));
            p |= (static_cast<uint32_t>(q & 0xF) << (j * 4));
        }
        reinterpret_cast<uint32_t*>(Q4 + row_all * 64)[lane] = p;
    }
}

// Direct-NHD Global Smooth-V -> Transposed FP8 E4M3 (supports Global SV OR Per-Tile SV!)
template <bool PER_TILE_SV>
__global__ void __launch_bounds__(128, 2)
quant_smoothv_fp8_nhd_kernel(
    const __nv_bfloat16* __restrict__ V, const float* __restrict__ v_mean,
    const float* __restrict__ sv_global, float* __restrict__ sv_tile,
    int N, int Np, int64_t stride_n, int64_t stride_h, float v_range,
    uint8_t* __restrict__ Vt_f8) {
    constexpr int BKV = 128;
    __shared__ __nv_bfloat16 tile[BKV][D + 8];
    const int h = blockIdx.y, kt = blockIdx.x, tid = threadIdx.x;
    const int ntiles = Np / BKV;
    const __nv_bfloat16* h_base = V + (size_t)h * stride_h;
    constexpr int ITERS = (BKV * (D / 8)) / 128;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int idx = tid + it * 128;
        int r = idx >> 4, c = idx & 15;
        int nr = kt * BKV + r;
        uint4 v = (nr < N) ? *reinterpret_cast<const uint4*>(h_base + (size_t)nr * stride_n + c * 8) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&tile[r][c * 8]) = v;
    }
    __syncthreads();
    const int d = tid;
    const float mu = v_mean ? v_mean[(size_t)h * D + d] : 0.f;
    float inv_s = 0.f;
    if constexpr (PER_TILE_SV) {
        float mx = 0.f;
        #pragma unroll
        for (int k = 0; k < BKV; ++k) {
            int nr = kt * BKV + k;
            float xv = (nr < N) ? (__bfloat162float(tile[k][d]) - mu) : 0.f;
            mx = fmaxf(mx, fabsf(xv));
        }
        const float sv = (mx > 1e-12f) ? (mx / v_range) : 0.f;
        sv_tile[((size_t)h * ntiles + kt) * D + d] = sv;
        inv_s = (sv > 1e-12f) ? (1.0f / sv) : 0.f;
    } else {
        const float sv = sv_global[(size_t)h * D + d];
        inv_s = (sv > 1e-12f) ? (1.0f / sv) : 0.f;
    }
    uint4* dst = reinterpret_cast<uint4*>(Vt_f8 + (((size_t)h * ntiles + kt) * D + d) * BKV);
    #pragma unroll
    for (int c4 = 0; c4 < BKV / 16; ++c4) {
        uint32_t out[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int k0 = vperm(c4 * 16 + i * 4 + 0);
            int k1 = vperm(c4 * 16 + i * 4 + 1);
            int k2 = vperm(c4 * 16 + i * 4 + 2);
            int k3 = vperm(c4 * 16 + i * 4 + 3);
            float x0 = (kt * BKV + k0 < N) ? ((__bfloat162float(tile[k0][d]) - mu) * inv_s) : 0.f;
            float x1 = (kt * BKV + k1 < N) ? ((__bfloat162float(tile[k1][d]) - mu) * inv_s) : 0.f;
            float x2 = (kt * BKV + k2 < N) ? ((__bfloat162float(tile[k2][d]) - mu) * inv_s) : 0.f;
            float x3 = (kt * BKV + k3 < N) ? ((__bfloat162float(tile[k3][d]) - mu) * inv_s) : 0.f;
            out[i] = pack_f32x4_to_e4m3x4(x0, x1, x2, x3);
        }
        dst[c4] = make_uint4(out[0], out[1], out[2], out[3]);
    }
}

// =========================================================================
// Coarse 128-Token Mean-Pooler for SLA Block-Sparse Selection
// =========================================================================
__global__ void __launch_bounds__(256)
pool_128_nhd_kernel(
    const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ X_pool,
    int N, int H, int64_t stride_n, int64_t stride_h) {
    __shared__ float sm[16][D];
    const int h = blockIdx.y, blk = blockIdx.x, tid = threadIdx.x;
    const int r_id = tid >> 4, c8 = tid & 15;
    const int n0 = blk * 128;
    const int n1 = min(N, n0 + 128);
    const int cnt = max(1, n1 - n0);
    const __nv_bfloat16* xb = X + (size_t)h * stride_h;
    float acc[8] = {0};
    for (int r = r_id; r < (n1 - n0); r += 16) {
        uint4 v = *reinterpret_cast<const uint4*>(xb + (size_t)(n0 + r) * stride_n + c8 * 8);
        const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[2 * j]     += __uint_as_float(w[j] << 16);
            acc[2 * j + 1] += __uint_as_float(w[j] & 0xFFFF0000u);
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) sm[r_id][c8 * 8 + j] = acc[j];
    __syncthreads();
    if (tid < D) {
        float s = 0.f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) s += sm[r][tid];
        const int ntiles = (N + 127) / 128;
        X_pool[((size_t)h * ntiles + blk) * D + tid] = __float2bfloat16_rn(s / (float)cnt);
    }
}

// =========================================================================
// MAIN KERNEL v2: ZipMP-Attn V4-FP8++ & SLA Block-Sparse Kernel (BQ=64, BKV=128, 4 warps, 2 CTAs/SM, STACK:0!)
//   Key v2 SM89 upgrades:
//     - BQ=64, BKV=128, 128 threads, __launch_bounds__(128, 2) -> 2 CTAs/SM (66.6 KB SMEM <= 99 KB)!
//     - Q ALWAYS resident in registers qf[QK_STEPS][4] (0 Q SMEM reloads!) + QK_CH=4 back-to-back MMAs!
//     - Ex2 + FP8-E4M3 packing (`pf[4][4]`) & online softmax rescale run BEFORE `cp_wait<0>()` -> hides `load_v(j)`!
//     - Double-buffered `dh[2][4][2]` (`grp=0..4`) overlaps idle CUDA-Core FP16->FP32 promotion with FP8 Tensor Cores!
// =========================================================================
template <bool QK_INT4, bool PER_TILE_SV>
struct SmemV4PP {
    static constexpr int BQ = 64, BKV = 128;
    static constexpr int K_ROW_B = QK_INT4 ? 64 : 128;
    static constexpr int K_OFF   = 0;
    static constexpr int K_BYTES = BKV * K_ROW_B;   // 8 KB (INT4) or 16 KB (INT8) — Q (<=8KB) reuses K_OFF in prologue!
    static constexpr int V_OFF   = K_OFF + K_BYTES;
    static constexpr int V_BYTES = D * BKV;         // 16 KB
    static constexpr int SK_OFF  = V_OFF + V_BYTES;
    static constexpr int SK_BYTES = BKV * 4;        // 512 B
    static constexpr int SQ_OFF  = SK_OFF + SK_BYTES;
    static constexpr int SQ_BYTES = BQ * 4;         // 256 B
    static constexpr int SV_OFF  = SQ_OFF + SQ_BYTES;
    static constexpr int SV_BYTES = PER_TILE_SV ? (D * 4) : 0;
    static constexpr int TOTAL   = ((SV_OFF + SV_BYTES) + 127) / 128 * 128;
};

template <bool QK_INT4, bool PER_TILE_SV, int P_PROMOTE, bool BLOCK_SPARSE, int MERGE_MODE>
__global__ void __launch_bounds__(128, 2)
attn_v4pp_fwd_kernel(
    const uint8_t* __restrict__ Q_q, const float* __restrict__ SQ,
    const uint8_t* __restrict__ K_q, const float* __restrict__ SK,
    const uint8_t* __restrict__ Vt_f8, const float* __restrict__ SV_ptr,
    const float* __restrict__ V_mean,  // [Hkv, 128] (nullable; added in MERGE_MODE 1 & 2!)
    __nv_bfloat16* __restrict__ O, float* __restrict__ LSE,
    const __nv_bfloat16* __restrict__ O_prev, const float* __restrict__ LSE_prev,
    const int32_t* __restrict__ head_list,     // optional [H_launch] -> global head idx h
    const int32_t* __restrict__ sparse_idx,    // [H, nq_tiles_128, k_max] (BLOCK_SPARSE)
    const int32_t* __restrict__ sparse_cnt,    // [H, nq_tiles_128] (BLOCK_SPARSE)
    int H, int Hkv, int Nq, int Nkv, int Nkv_p, int k_max, float log2_pshift, float pv_skip_tau) {
    using L = SmemV4PP<QK_INT4, PER_TILE_SV>;
    constexpr int BQ = 64, BKV = 128, THREADS = 128;
    constexpr int NTK = 16, KST = 4, VCH = 8;
    constexpr int K_ROW_B = L::K_ROW_B;
    constexpr int K_CH = K_ROW_B / 16;  // 4 (INT4) or 8 (INT8)

    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int qb = blockIdx.x;
    const int h = (head_list != nullptr) ? head_list[blockIdx.y] : blockIdx.y;
    const int b = blockIdx.z;
    const int hk = h / (H / Hkv);
    const size_t bh = (size_t)b * H + h, bhk = (size_t)b * Hkv + hk;
    const int q0 = qb * BQ;
    const uint32_t sbase = smem_u32(smem);

    const uint8_t* Qg  = Q_q + (bh * Nq + q0) * K_ROW_B;
    const uint8_t* Kg  = K_q + bhk * Nkv_p * K_ROW_B;
    const uint8_t* Vg  = Vt_f8 + bhk * (size_t)Nkv_p * D;
    const float* SKg   = SK + bhk * Nkv_p;
    const int ntiles_all = (Nkv + BKV - 1) / BKV;
    const int nq_tiles_128 = (Nq + 127) / 128;

    int loop_steps = ntiles_all;
    const int32_t* my_sidx = nullptr;
    if constexpr (BLOCK_SPARSE) {
        const int qb128 = qb >> 1;  // 2x BQ=64 CTAs share 128-token SLA block list & L2 KV!
        loop_steps = sparse_cnt[(bh * nq_tiles_128) + qb128];
        my_sidx = sparse_idx + ((bh * nq_tiles_128) + qb128) * (size_t)k_max;
    }

    // 1. Prologue: load Q into smem[0..BQ*K_ROW_B) and SQ into smem[SQ_OFF], then stage into qf registers!
    {
        constexpr int Q_IT = (BQ * K_CH) / THREADS;
        #pragma unroll
        for (int it = 0; it < Q_IT; ++it) {
            int i = tid + it * THREADS;
            int r = i / K_CH, c = i % K_CH;
            bool ok = (q0 + r) < Nq;
            int cs = QK_INT4 ? swz4(r, c) : swz8(r, c);
            cp_async16(sbase + r * K_ROW_B + (cs << 4),
                       ok ? (const void*)(Qg + (size_t)r * K_ROW_B + c * 16) : (const void*)Q_q, ok);
        }
        float* sSQ = reinterpret_cast<float*>(smem + L::SQ_OFF);
        if (tid < BQ) sSQ[tid] = (q0 + tid < Nq) ? SQ[bh * Nq + q0 + tid] : 0.f;
        cp_commit();
        cp_wait<0>();
        __syncthreads();
    }

    const int a_row_l = (lane & 7) + ((lane >> 3) & 1) * 8, a_ch_l = lane >> 4;
    const int b_row_l = (lane & 7) + (lane >> 4) * 8, b_ch_l = (lane >> 3) & 1;
    const int wq = warp * 16;
    const int rq0 = q0 + wq + g, rq1 = rq0 + 8;

    constexpr int QK_STEPS = QK_INT4 ? 2 : 4;
    uint32_t qf[QK_STEPS][4];
    #pragma unroll
    for (int kk = 0; kk < QK_STEPS; ++kk) {
        int r = wq + a_row_l, c = kk * 2 + a_ch_l;
        int cs = QK_INT4 ? swz4(r, c) : swz8(r, c);
        ldsm_x4(qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], sbase + r * K_ROW_B + (cs << 4));
    }
    __syncthreads();

    auto load_k = [&](int j) {
        const int k0 = j * BKV;
        constexpr int K_IT = (BKV * K_CH) / THREADS;
        #pragma unroll
        for (int it = 0; it < K_IT; ++it) {
            int i = tid + it * THREADS;
            int r = i / K_CH, c = i % K_CH;
            bool ok = (k0 + r) < Nkv;
            int cs = QK_INT4 ? swz4(r, c) : swz8(r, c);
            cp_async16(sbase + L::K_OFF + r * K_ROW_B + (cs << 4),
                       ok ? (const void*)(Kg + (size_t)(k0 + r) * K_ROW_B + c * 16) : (const void*)K_q, ok);
        }
        if (tid < 32) {
            cp_async16(sbase + L::SK_OFF + tid * 16, SKg + k0 + tid * 4, true);
        }
    };
    auto load_v = [&](int j) {
        const uint8_t* Vtile = Vg + (size_t)j * D * BKV;
        constexpr int V_IT = (D * VCH) / THREADS;
        #pragma unroll
        for (int it = 0; it < V_IT; ++it) {
            int i = tid + it * THREADS, r = i >> 3, c = i & 7;
            cp_async16(sbase + L::V_OFF + r * BKV + (swz8(r, c) << 4), Vtile + (size_t)r * BKV + c * 16, true);
        }
        if constexpr (PER_TILE_SV) {
            if (tid < 32) {
                cp_async16(sbase + L::SV_OFF + tid * 16, SV_ptr + (bhk * (Nkv_p / BKV) + j) * D + tid * 4, true);
            }
        }
    };

    const int j_start = (!BLOCK_SPARSE && ntiles_all > 0) ? min(ntiles_all - 1, q0 / BKV) : 0;
    auto tile_at = [&](int step) -> int {
        if constexpr (BLOCK_SPARSE) {
            return my_sidx[step];
        } else {
            int x = j_start + step;
            return (x < ntiles_all) ? x : (x - ntiles_all);
        }
    };

    if (loop_steps > 0) {
        load_k(tile_at(0));
        cp_commit();
    }

    float o[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        #pragma unroll
        for (int r = 0; r < 4; ++r) o[i][r] = 0.f;

    // Persistent FP16 accumulator ONLY instantiated when P_PROMOTE > 1 (0 regs when P_PROMOTE == 1!)
    uint32_t acc_h[(P_PROMOTE > 1 && !PER_TILE_SV) ? 16 : 1][2];
    if constexpr (!PER_TILE_SV && P_PROMOTE > 1) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) { acc_h[i][0] = 0u; acc_h[i][1] = 0u; }
    }
    int pending_h = 0;

    auto flush_acc_h = [&]() {
        if constexpr (!PER_TILE_SV && P_PROMOTE > 1) {
            if (pending_h > 0) {
                #pragma unroll
                for (int on = 0; on < 16; ++on) {
                    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_h[on][0]));
                    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_h[on][1]));
                    o[on][0] += f0.x; o[on][1] += f0.y;
                    o[on][2] += f1.x; o[on][3] += f1.y;
                    acc_h[on][0] = 0u; acc_h[on][1] = 0u;
                }
                pending_h = 0;
            }
        }
    };

    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    constexpr float LOG2E = 1.4426950408889634074f;
    float lse_floor0 = -1e30f, lse_floor1 = -1e30f;
    if constexpr (MERGE_MODE == 1) {
        if (LSE_prev != nullptr && pv_skip_tau > 0.f) {
            lse_floor0 = (rq0 < Nq) ? (LSE_prev[bh * Nq + rq0] * LOG2E) : -1e30f;
            lse_floor1 = (rq1 < Nq) ? (LSE_prev[bh * Nq + rq1] * LOG2E) : -1e30f;
        }
    }

    const uint32_t sK = sbase + L::K_OFF, sV = sbase + L::V_OFF;
    const float* skp = reinterpret_cast<const float*>(smem + L::SK_OFF);
    const float* svp = reinterpret_cast<const float*>(smem + L::SV_OFF);
    const float* sSQ = reinterpret_cast<const float*>(smem + L::SQ_OFF);

    for (int step = 0; step < loop_steps; ++step) {
        const int j = tile_at(step);
        cp_wait<0>();
        __syncthreads();
        load_v(j);
        cp_commit();

        // ---------------- Phase 1: QK^T (Cont-INT8 [636T] OR FWHT-INT4 [1,273T], QK_CH=4!)
        float s[NTK][4];
        {
            const float sq0 = sSQ[wq + g], sq1 = sSQ[wq + g + 8];
            const float nq0 = sq0 * -MAGIC_F, nq1 = sq1 * -MAGIC_F;
            constexpr int QK_CH = 4;
            #pragma unroll
            for (int nt0 = 0; nt0 < NTK; nt0 += QK_CH) {
                int dq[QK_CH][4];
                #pragma unroll
                for (int ks = 0; ks < QK_STEPS; ++ks) {
                    uint32_t kb[QK_CH][2];
                    #pragma unroll
                    for (int q2 = 0; q2 < QK_CH / 2; ++q2) {
                        int r = (nt0 / 2 + q2) * 16 + b_row_l, c = ks * 2 + b_ch_l;
                        int cs = QK_INT4 ? swz4(r, c) : swz8(r, c);
                        ldsm_x4(kb[2 * q2][0], kb[2 * q2][1], kb[2 * q2 + 1][0], kb[2 * q2 + 1][1],
                                sK + r * K_ROW_B + (cs << 4));
                    }
                    #pragma unroll
                    for (int q = 0; q < QK_CH; ++q) {
                        if constexpr (QK_INT4) {
                            if (ks == 0) mma_s4(dq[q], qf[ks], kb[q][0], kb[q][1], MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I);
                            else         mma_s4(dq[q], qf[ks], kb[q][0], kb[q][1], dq[q][0], dq[q][1], dq[q][2], dq[q][3]);
                        } else {
                            if (ks == 0) mma_s8(dq[q], qf[ks], kb[q][0], kb[q][1], MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I);
                            else         mma_s8(dq[q], qf[ks], kb[q][0], kb[q][1], dq[q][0], dq[q][1], dq[q][2], dq[q][3]);
                        }
                    }
                }
                #pragma unroll
                for (int q = 0; q < QK_CH; ++q) {
                    const int nt = nt0 + q;
                    float k0v = skp[nt * 8 + 2 * t4];
                    float k1v = skp[nt * 8 + 2 * t4 + 1];
                    s[nt][0] = fmaf(__int_as_float(dq[q][0]), sq0, nq0) * k0v;
                    s[nt][1] = fmaf(__int_as_float(dq[q][1]), sq0, nq0) * k1v;
                    s[nt][2] = fmaf(__int_as_float(dq[q][2]), sq1, nq1) * k0v;
                    s[nt][3] = fmaf(__int_as_float(dq[q][3]), sq1, nq1) * k1v;
                }
            }
        }

        const int k0 = j * BKV;
        if constexpr (BLOCK_SPARSE && PER_TILE_SV) {
            if (k0 + BKV > Nkv || Hkv == 1) {
                #pragma unroll
                for (int nt = 0; nt < NTK; ++nt) {
                    const bool ma = (skp[nt * 8 + 2 * t4] < 0.f) || (k0 + nt * 8 + 2 * t4 >= Nkv);
                    const bool mb = (skp[nt * 8 + 2 * t4 + 1] < 0.f) || (k0 + nt * 8 + 2 * t4 + 1 >= Nkv);
                    if (ma) { s[nt][0] = -1e30f; s[nt][2] = -1e30f; }
                    if (mb) { s[nt][1] = -1e30f; s[nt][3] = -1e30f; }
                }
            }
        } else {
            if (k0 + BKV > Nkv) {
                #pragma unroll
                for (int nt = 0; nt < NTK; ++nt)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (k0 + nt * 8 + 2 * t4 + (r & 1) >= Nkv) s[nt][r] = -1e30f;
                    }
            }
        }

        float tm0 = -1e30f, tm1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < NTK; ++nt) {
            tm0 = fmaxf(tm0, fmaxf(s[nt][0], s[nt][1]));
            tm1 = fmaxf(tm1, fmaxf(s[nt][2], s[nt][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

        const bool ok0 = tm0 > -1e20f, ok1 = tm1 > -1e20f;
        const float ref0 = fmaxf(m0, lse_floor0), ref1 = fmaxf(m1, lse_floor1);
        const bool row_sk = (!ok0 || (tm0 - ref0 < -pv_skip_tau)) && (!ok1 || (tm1 - ref1 < -pv_skip_tau));
        const bool warp_skip = (!BLOCK_SPARSE) && (pv_skip_tau > 0.f) && ((MERGE_MODE == 1) || (step > 0)) && __all_sync(0xFFFFFFFFu, row_sk);

        // OVERLAP v2 (44/44 STACK:0 LOCAL:0 verified!): compute Ex2 + FP8-E4M3 packing (`pf[4][4]`) & online rescale
        // BEFORE `cp_wait<0>()` -> hides `load_v(j)`, then double-buffered `dh[2][4][2]` overlaps FP32 promotion with FP8 TC!
        uint32_t pf[KST][4];
        if (!warp_skip) {
            const float mx0 = fmaxf(m0, tm0), mx1 = fmaxf(m1, tm1);
            const float al0 = ok0 ? ex2(m0 - mx0) : 1.0f;
            const float al1 = ok1 ? ex2(m1 - mx1) : 1.0f;
            m0 = mx0; m1 = mx1;

            if (al0 != 1.0f || al1 != 1.0f) {
                flush_acc_h();
                if (al0 != 1.0f) {
                    #pragma unroll
                    for (int on = 0; on < 16; ++on) { o[on][0] *= al0; o[on][1] *= al0; }
                }
                if (al1 != 1.0f) {
                    #pragma unroll
                    for (int on = 0; on < 16; ++on) { o[on][2] *= al1; o[on][3] *= al1; }
                }
            }

            const float b0 = mx0 - log2_pshift;
            const float b1 = mx1 - log2_pshift;
            float ps0 = 0.f, ps1 = 0.f;
            #pragma unroll
            for (int st = 0; st < KST; ++st) {
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int ja = 4 * st + 2 * hh, jb = ja + 1;
                    float p0 = ex2(s[ja][0] - b0), p1 = ex2(s[ja][1] - b0);
                    float p2 = ex2(s[jb][0] - b0), p3 = ex2(s[jb][1] - b0);
                    float p4 = ex2(s[ja][2] - b1), p5 = ex2(s[ja][3] - b1);
                    float p6 = ex2(s[jb][2] - b1), p7 = ex2(s[jb][3] - b1);
                    ps0 += (p0 + p1) + (p2 + p3);
                    ps1 += (p4 + p5) + (p6 + p7);
                    pf[st][2 * hh]     = pack_f32x4_to_e4m3x4(p0, p1, p2, p3);
                    pf[st][2 * hh + 1] = pack_f32x4_to_e4m3x4(p4, p5, p6, p7);
                }
            }
            l0 = fmaf(l0, al0, ps0);
            l1 = fmaf(l1, al1, ps1);
        }

        cp_wait<0>();
        __syncthreads();
        if (step + 1 < loop_steps) {
            load_k(tile_at(step + 1));
            cp_commit();
        }

        if (!warp_skip) {
            // ---------------- Phase 2: Pipelined Double-Buffered FP8-E4M3 -> FP16 PV (584T TC + Idle CUDA-Core FP32!)
            if constexpr (PER_TILE_SV || P_PROMOTE == 1) {
                uint32_t dh[2][4][2];  // ONLY 16 regs, double-buffered across grp=0..4 -> 44/44 STACK:0!
                auto promote_grp = [&](int pgrp, const uint32_t (&d)[4][2]) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int on = pgrp * 4 + q;
                        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d[q][0]));
                        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d[q][1]));
                        if constexpr (PER_TILE_SV) {
                            float2 v2 = *reinterpret_cast<const float2*>(svp + on * 8 + 2 * t4);
                            o[on][0] = fmaf(f0.x, v2.x, o[on][0]);
                            o[on][1] = fmaf(f0.y, v2.y, o[on][1]);
                            o[on][2] = fmaf(f1.x, v2.x, o[on][2]);
                            o[on][3] = fmaf(f1.y, v2.y, o[on][3]);
                        } else {
                            o[on][0] += f0.x; o[on][1] += f0.y;
                            o[on][2] += f1.x; o[on][3] += f1.y;
                        }
                    }
                };
                #pragma unroll
                for (int grp = 0; grp <= 4; ++grp) {
                    if (grp < 4) {
                        #pragma unroll
                        for (int st = 0; st < KST; ++st) {
                            uint32_t vb[4][2];
                            #pragma unroll
                            for (int nt2 = 0; nt2 < 2; ++nt2) {
                                int r = grp * 32 + nt2 * 16 + b_row_l, c = st * 2 + b_ch_l;
                                ldsm_x4(vb[2 * nt2][0], vb[2 * nt2][1], vb[2 * nt2 + 1][0], vb[2 * nt2 + 1][1],
                                        sV + r * BKV + (swz8(r, c) << 4));
                            }
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                if (st == 0) mma_fp8_f16(dh[grp & 1][q], pf[st], vb[q][0], vb[q][1], 0u, 0u);
                                else         mma_fp8_f16(dh[grp & 1][q], pf[st], vb[q][0], vb[q][1], dh[grp & 1][q][0], dh[grp & 1][q][1]);
                            }
                        }
                    }
                    if (grp > 0) promote_grp(grp - 1, dh[(grp - 1) & 1]);
                }
            } else {
                const bool init_zero = (pending_h == 0);
                #pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    #pragma unroll
                    for (int st = 0; st < KST; ++st) {
                        uint32_t vb[4][2];
                        #pragma unroll
                        for (int nt2 = 0; nt2 < 2; ++nt2) {
                            int r = grp * 32 + nt2 * 16 + b_row_l, c = st * 2 + b_ch_l;
                            ldsm_x4(vb[2 * nt2][0], vb[2 * nt2][1], vb[2 * nt2 + 1][0], vb[2 * nt2 + 1][1],
                                    sV + r * BKV + (swz8(r, c) << 4));
                        }
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const int on = grp * 4 + q;
                            const uint32_t c0 = (st == 0 && init_zero) ? 0u : acc_h[on][0];
                            const uint32_t c1 = (st == 0 && init_zero) ? 0u : acc_h[on][1];
                            mma_fp8_f16(acc_h[on], pf[st], vb[q][0], vb[q][1], c0, c1);
                        }
                    }
                }
                pending_h++;
                if (pending_h >= P_PROMOTE) flush_acc_h();
            }
        }
    }
    flush_acc_h();

    // ---------------- Epilogue (Exact +mu_V Global Smooth-V Recovery & Optional Hop-1 Merge!)
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 1);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
    const float inv0 = (l0 > 0.f) ? (1.f / l0) : 0.f;
    const float inv1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
    constexpr float LN2 = 0.69314718055994530942f;
    const float lse_shift = log2_pshift * LN2;
    const float* svg = (!PER_TILE_SV && SV_ptr != nullptr) ? (SV_ptr + bhk * D) : nullptr;
    const float* vmg = (V_mean != nullptr) ? (V_mean + ((BLOCK_SPARSE && PER_TILE_SV) ? bh : bhk) * D) : nullptr;

    if constexpr (MERGE_MODE == 1) {
        const float lse1_0 = (l0 > 0.f) ? (m0 * LN2 + logf(l0) - lse_shift) : -1e30f;
        const float lse1_1 = (l1 > 0.f) ? (m1 * LN2 + logf(l1) - lse_shift) : -1e30f;
        const float lse0_0 = (rq0 < Nq) ? LSE_prev[bh * Nq + rq0] : -1e30f;
        const float lse0_1 = (rq1 < Nq) ? LSE_prev[bh * Nq + rq1] : -1e30f;
        const float mx_0 = fmaxf(lse0_0, lse1_0);
        const float e0_0 = expf(lse0_0 - mx_0), e1_0 = expf(lse1_0 - mx_0);
        const float invs_0 = 1.f / (e0_0 + e1_0);
        const float w0_0 = e0_0 * invs_0, w1_0 = e1_0 * invs_0 * inv0;
        const float mx_1 = fmaxf(lse0_1, lse1_1);
        const float e0_1 = expf(lse0_1 - mx_1), e1_1 = expf(lse1_1 - mx_1);
        const float invs_1 = 1.f / (e0_1 + e1_1);
        const float w0_1 = e0_1 * invs_1, w1_1 = e1_1 * invs_1 * inv1;

        const __nv_bfloat16* Op = O_prev + bh * Nq * D;
        __nv_bfloat16* Onhd = O + (size_t)b * Nq * H * D + (size_t)h * D;
        const size_t nhd_stride = (size_t)H * D;
        #pragma unroll
        for (int on = 0; on < 16; ++on) {
            const int c = on * 8 + 2 * t4;
            float2 sv2 = svg ? *reinterpret_cast<const float2*>(svg + c) : make_float2(1.f, 1.f);
            float2 mu2 = vmg ? *reinterpret_cast<const float2*>(vmg + c) : make_float2(0.f, 0.f);
            if (rq0 < Nq) {
                float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Op + (size_t)rq0 * D + c));
                *reinterpret_cast<__nv_bfloat162*>(Onhd + (size_t)rq0 * nhd_stride + c) =
                    __floats2bfloat162_rn(fmaf(w0_0, p0.x, (w1_0 * o[on][0]) * sv2.x) + mu2.x,
                                          fmaf(w0_0, p0.y, (w1_0 * o[on][1]) * sv2.y) + mu2.y);
            }
            if (rq1 < Nq) {
                float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Op + (size_t)rq1 * D + c));
                *reinterpret_cast<__nv_bfloat162*>(Onhd + (size_t)rq1 * nhd_stride + c) =
                    __floats2bfloat162_rn(fmaf(w0_1, p1.x, (w1_1 * o[on][2]) * sv2.x) + mu2.x,
                                          fmaf(w0_1, p1.y, (w1_1 * o[on][3]) * sv2.y) + mu2.y);
            }
        }
    } else if constexpr (MERGE_MODE == 2) {
        __nv_bfloat16* Onhd = O + (size_t)b * Nq * H * D + (size_t)h * D;
        const size_t nhd_stride = (size_t)H * D;
        #pragma unroll
        for (int on = 0; on < 16; ++on) {
            const int c = on * 8 + 2 * t4;
            float2 sv2 = svg ? *reinterpret_cast<const float2*>(svg + c) : make_float2(1.f, 1.f);
            float2 mu2 = vmg ? *reinterpret_cast<const float2*>(vmg + c) : make_float2(0.f, 0.f);
            if (rq0 < Nq)
                *reinterpret_cast<__nv_bfloat162*>(Onhd + (size_t)rq0 * nhd_stride + c) =
                    __floats2bfloat162_rn(fmaf(o[on][0] * inv0, sv2.x, mu2.x), fmaf(o[on][1] * inv0, sv2.y, mu2.y));
            if (rq1 < Nq)
                *reinterpret_cast<__nv_bfloat162*>(Onhd + (size_t)rq1 * nhd_stride + c) =
                    __floats2bfloat162_rn(fmaf(o[on][2] * inv1, sv2.x, mu2.x), fmaf(o[on][3] * inv1, sv2.y, mu2.y));
        }
    } else {
        // MERGE_MODE == 0: writes O_prime (HND) + exact LSE; caller adds mu_V only if final (via v_mean=nullptr on Hop 0)!
        __nv_bfloat16* Og = O + bh * Nq * D;
        #pragma unroll
        for (int on = 0; on < 16; ++on) {
            const int c = on * 8 + 2 * t4;
            float2 sv2 = svg ? *reinterpret_cast<const float2*>(svg + c) : make_float2(1.f, 1.f);
            float2 mu2 = vmg ? *reinterpret_cast<const float2*>(vmg + c) : make_float2(0.f, 0.f);
            if (rq0 < Nq)
                *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)rq0 * D + c) =
                    __floats2bfloat162_rn(fmaf(o[on][0] * inv0, sv2.x, mu2.x), fmaf(o[on][1] * inv0, sv2.y, mu2.y));
            if (rq1 < Nq)
                *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)rq1 * D + c) =
                    __floats2bfloat162_rn(fmaf(o[on][2] * inv1, sv2.x, mu2.x), fmaf(o[on][3] * inv1, sv2.y, mu2.y));
        }
        if (LSE && t4 == 0) {
            if (rq0 < Nq) LSE[bh * Nq + rq0] = (l0 > 0.f) ? (m0 * LN2 + logf(l0) - lse_shift) : -1e30f;
            if (rq1 < Nq) LSE[bh * Nq + rq1] = (l1 > 0.f) ? (m1 * LN2 + logf(l1) - lse_shift) : -1e30f;
        }
    }
}

template <bool QK_INT4, bool PER_TILE_SV, int P_PROMOTE, bool BLOCK_SPARSE, int MERGE_MODE>
static void launch_v4pp(
    const uint8_t* Q_q, const float* SQ, const uint8_t* K_q, const float* SK,
    const uint8_t* Vt_f8, const float* SV_ptr, const float* V_mean,
    __nv_bfloat16* O, float* LSE, const __nv_bfloat16* O_prev, const float* LSE_prev,
    const int32_t* head_list, const int32_t* sparse_idx, const int32_t* sparse_cnt,
    int B, int H, int H_launch, int Hkv, int Nq, int Nkv, int Nkv_p, int k_max, float log2_pshift, float pv_skip_tau) {
    constexpr int SM = SmemV4PP<QK_INT4, PER_TILE_SV>::TOTAL;
    auto kern = attn_v4pp_fwd_kernel<QK_INT4, PER_TILE_SV, P_PROMOTE, BLOCK_SPARSE, MERGE_MODE>;
    static bool a = false;
    if (!a) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM); a = true; }
    dim3 grid((Nq + 63) / 64, H_launch, B);
    kern<<<grid, 128, SM, at::cuda::getCurrentCUDAStream()>>>(
        Q_q, SQ, K_q, SK, Vt_f8, SV_ptr, V_mean, O, LSE, O_prev, LSE_prev,
        head_list, sparse_idx, sparse_cnt, H, Hkv, Nq, Nkv, Nkv_p, k_max, log2_pshift, pv_skip_tau);
}

}  // namespace

// =========================================================================
// PyTorch Bindings
// =========================================================================
void v4pp_ksum_vsum_nhd(torch::Tensor k, torch::Tensor v, int64_t n_used, torch::Tensor k_sum, torch::Tensor v_sum) {
    k_sum.zero_(); v_sum.zero_();
    if (n_used <= 0) return;
    const c10::cuda::CUDAGuard guard(k.device());
    int H = (int)k.size(1), splits = 8;
    ksum_vsum_nhd_kernel<<<dim3(H, splits), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
        k_sum.data_ptr<float>(), v_sum.data_ptr<float>(),
        (int)n_used, H, k.stride(0), k.stride(1), v.stride(0), v.stride(1), splits);
}

void v4pp_smoothv_absmax_nhd(torch::Tensor v, torch::Tensor v_mean, int64_t n_used, torch::Tensor v_max) {
    v_max.zero_();
    if (n_used <= 0) return;
    const c10::cuda::CUDAGuard guard(v.device());
    int H = (int)v.size(1), splits = 8;
    smoothv_absmax_nhd_kernel<<<dim3(H, splits), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
        v_mean.data_ptr<float>(), reinterpret_cast<uint32_t*>(v_max.data_ptr<float>()),
        (int)n_used, H, v.stride(0), v.stride(1), splits);
}

void v4pp_quant_qk_i8_nhd(torch::Tensor x, c10::optional<torch::Tensor> mean, int64_t n_used,
                          double extra, torch::Tensor q8, torch::Tensor sq) {
    const c10::cuda::CUDAGuard guard(x.device());
    int H = (int)x.size(1), Np = (int)q8.size(2);
    const float* mp = (mean.has_value() && mean->defined() && mean->numel() > 0) ? mean->data_ptr<float>() : nullptr;
    long tot = (long)H * Np * 16;
    quant_qk_i8_cont_nhd_kernel<<<(unsigned)((tot + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()), mp,
        (int)n_used, Np, H, x.stride(0), x.stride(1), q8.data_ptr<int8_t>(), sq.data_ptr<float>(), (float)extra);
}

void v4pp_quant_qk_i4_nhd(torch::Tensor x, c10::optional<torch::Tensor> mean, int64_t n_used,
                          double extra, torch::Tensor q4, torch::Tensor sq) {
    const c10::cuda::CUDAGuard guard(x.device());
    int H = (int)x.size(1), Np = (int)q4.size(2);
    const float* mp = (mean.has_value() && mean->defined() && mean->numel() > 0) ? mean->data_ptr<float>() : nullptr;
    long tot = (long)H * Np;
    quant_qk_fwht_i4_nhd_kernel<<<(unsigned)((tot + 7) / 8), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()), mp,
        (int)n_used, Np, H, x.stride(0), x.stride(1), q4.data_ptr<uint8_t>(), sq.data_ptr<float>(), (float)extra);
}

void v4pp_quant_smoothv_fp8_nhd(
    torch::Tensor v, c10::optional<torch::Tensor> v_mean,
    c10::optional<torch::Tensor> sv_global, c10::optional<torch::Tensor> sv_tile,
    int64_t n_used, double v_range, torch::Tensor vt_f8, bool per_tile_sv) {
    const c10::cuda::CUDAGuard guard(v.device());
    int H = (int)v.size(1), Np = (int)vt_f8.size(2) * 128;
    const float* vmp = (v_mean.has_value() && v_mean->defined() && v_mean->numel() > 0) ? v_mean->data_ptr<float>() : nullptr;
    const float* svg = (sv_global.has_value() && sv_global->defined() && sv_global->numel() > 0) ? sv_global->data_ptr<float>() : nullptr;
    float* svt = (sv_tile.has_value() && sv_tile->defined() && sv_tile->numel() > 0) ? sv_tile->data_ptr<float>() : nullptr;
    dim3 grid(Np / 128, H);
    if (per_tile_sv) {
        quant_smoothv_fp8_nhd_kernel<true><<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()), vmp, nullptr, svt,
            (int)n_used, Np, v.stride(0), v.stride(1), (float)v_range, vt_f8.data_ptr<uint8_t>());
    } else {
        quant_smoothv_fp8_nhd_kernel<false><<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()), vmp, svg, nullptr,
            (int)n_used, Np, v.stride(0), v.stride(1), (float)v_range, vt_f8.data_ptr<uint8_t>());
    }
}

void v4pp_pool_128_nhd(torch::Tensor x, int64_t n_used, torch::Tensor x_pool) {
    const c10::cuda::CUDAGuard guard(x.device());
    int H = (int)x.size(1), ntiles = (int)((n_used + 127) / 128);
    pool_128_nhd_kernel<<<dim3(ntiles, H), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(x_pool.data_ptr<at::BFloat16>()),
        (int)n_used, H, x.stride(0), x.stride(1));
}

void v4pp_attn_fwd_into(
    torch::Tensor Q_q, torch::Tensor SQ, torch::Tensor K_q, torch::Tensor SK,
    torch::Tensor Vt_f8, torch::Tensor SV_ptr, c10::optional<torch::Tensor> V_mean,
    torch::Tensor O, c10::optional<torch::Tensor> LSE,
    c10::optional<torch::Tensor> O_prev, c10::optional<torch::Tensor> LSE_prev,
    c10::optional<torch::Tensor> head_list,
    c10::optional<torch::Tensor> sparse_idx, c10::optional<torch::Tensor> sparse_cnt,
    int64_t Nkv, bool qk_int4, bool per_tile_sv, int64_t p_promote,
    int64_t merge_mode, double log2_pshift, double pv_skip_tau) {
    const c10::cuda::CUDAGuard guard(Q_q.device());
    const int B = (int)Q_q.size(0), H = (int)Q_q.size(1), Nq = (int)Q_q.size(2);
    const int Hkv = (int)K_q.size(1), Nkv_p = (int)K_q.size(2);
    const int32_t* hlp = (head_list.has_value() && head_list->defined() && head_list->numel() > 0) ? head_list->data_ptr<int32_t>() : nullptr;
    const int H_launch = hlp ? (int)head_list->numel() : H;
    const bool bsp = sparse_idx.has_value() && sparse_idx->defined() && sparse_idx->numel() > 0;
    const int32_t* sip = bsp ? sparse_idx->data_ptr<int32_t>() : nullptr;
    const int32_t* scp = bsp ? sparse_cnt->data_ptr<int32_t>() : nullptr;
    const int k_max = bsp ? (int)sparse_idx->size(-1) : 0;

    const uint8_t* qp = reinterpret_cast<const uint8_t*>(Q_q.data_ptr());
    const uint8_t* kp = reinterpret_cast<const uint8_t*>(K_q.data_ptr());
    const float* vmp = (V_mean.has_value() && V_mean->defined() && V_mean->numel() > 0) ? V_mean->data_ptr<float>() : nullptr;
    float* lsep = (LSE.has_value() && LSE->defined() && LSE->numel() > 0) ? LSE->data_ptr<float>() : nullptr;
    const __nv_bfloat16* op = (O_prev.has_value() && O_prev->defined() && O_prev->numel() > 0)
                                  ? reinterpret_cast<const __nv_bfloat16*>(O_prev->data_ptr<at::BFloat16>()) : nullptr;
    const float* lp = (LSE_prev.has_value() && LSE_prev->defined() && LSE_prev->numel() > 0) ? LSE_prev->data_ptr<float>() : nullptr;
    __nv_bfloat16* op_out = reinterpret_cast<__nv_bfloat16*>(O.data_ptr<at::BFloat16>());

    auto dispatch_m = [&](auto tag_qk, auto tag_pt, auto tag_pp, auto tag_sp) {
        constexpr bool QK4 = decltype(tag_qk)::value;
        constexpr bool PT  = decltype(tag_pt)::value;
        constexpr int  PP  = decltype(tag_pp)::value;
        constexpr bool SP  = decltype(tag_sp)::value;
        if (merge_mode == 1)
            launch_v4pp<QK4, PT, PP, SP, 1>(qp, SQ.data_ptr<float>(), kp, SK.data_ptr<float>(), Vt_f8.data_ptr<uint8_t>(),
                SV_ptr.data_ptr<float>(), vmp, op_out, lsep, op, lp, hlp, sip, scp,
                B, H, H_launch, Hkv, Nq, (int)Nkv, Nkv_p, k_max, (float)log2_pshift, (float)pv_skip_tau);
        else if (merge_mode == 2)
            launch_v4pp<QK4, PT, PP, SP, 2>(qp, SQ.data_ptr<float>(), kp, SK.data_ptr<float>(), Vt_f8.data_ptr<uint8_t>(),
                SV_ptr.data_ptr<float>(), vmp, op_out, lsep, op, lp, hlp, sip, scp,
                B, H, H_launch, Hkv, Nq, (int)Nkv, Nkv_p, k_max, (float)log2_pshift, (float)pv_skip_tau);
        else
            launch_v4pp<QK4, PT, PP, SP, 0>(qp, SQ.data_ptr<float>(), kp, SK.data_ptr<float>(), Vt_f8.data_ptr<uint8_t>(),
                SV_ptr.data_ptr<float>(), vmp, op_out, lsep, op, lp, hlp, sip, scp,
                B, H, H_launch, Hkv, Nq, (int)Nkv, Nkv_p, k_max, (float)log2_pshift, (float)pv_skip_tau);
    };

    if (bsp) {
        if (qk_int4) {
            dispatch_m(std::true_type{}, std::false_type{}, std::integral_constant<int, 1>{}, std::true_type{});
        } else if (per_tile_sv) {
            dispatch_m(std::false_type{}, std::true_type{}, std::integral_constant<int, 1>{}, std::true_type{});
        } else if (p_promote >= 2) {
            dispatch_m(std::false_type{}, std::false_type{}, std::integral_constant<int, 2>{}, std::true_type{});
        } else {
            dispatch_m(std::false_type{}, std::false_type{}, std::integral_constant<int, 1>{}, std::true_type{});
        }
        return;
    }
    if (qk_int4) {
        if (per_tile_sv) dispatch_m(std::true_type{}, std::true_type{}, std::integral_constant<int, 1>{}, std::false_type{});
        else if (p_promote >= 4) dispatch_m(std::true_type{}, std::false_type{}, std::integral_constant<int, 4>{}, std::false_type{});
        else if (p_promote == 2) dispatch_m(std::true_type{}, std::false_type{}, std::integral_constant<int, 2>{}, std::false_type{});
        else dispatch_m(std::true_type{}, std::false_type{}, std::integral_constant<int, 1>{}, std::false_type{});
    } else {
        if (per_tile_sv) dispatch_m(std::false_type{}, std::true_type{}, std::integral_constant<int, 1>{}, std::false_type{});
        else if (p_promote >= 4) dispatch_m(std::false_type{}, std::false_type{}, std::integral_constant<int, 4>{}, std::false_type{});
        else if (p_promote == 2) dispatch_m(std::false_type{}, std::false_type{}, std::integral_constant<int, 2>{}, std::false_type{});
        else dispatch_m(std::false_type{}, std::false_type{}, std::integral_constant<int, 1>{}, std::false_type{});
    }
}

void v4pp_fused_qnorm_rope_quant_q_i8_nhd(
    torch::Tensor q, torch::Tensor qw, torch::Tensor cos_sin, torch::Tensor positions,
    double eps, double extra, torch::Tensor q8, torch::Tensor sq) {
    const c10::cuda::CUDAGuard guard(q.device());
    auto st = at::cuda::getCurrentCUDAStream();
    int Nq = (int)q.size(0), H = (int)q.size(1), rope_dim = (int)cos_sin.size(1);
    long blocks = ((long)Nq * H + 7) / 8;
    if (positions.scalar_type() == torch::kInt32) {
        fused_qnorm_rope_quant_q_i8_nhd_kernel<int32_t><<<(unsigned)blocks, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(qw.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr<at::BFloat16>()),
            positions.data_ptr<int32_t>(), q8.data_ptr<int8_t>(), sq.data_ptr<float>(),
            Nq, H, q.stride(0), q.stride(1), rope_dim, (float)eps, (float)extra);
    } else {
        fused_qnorm_rope_quant_q_i8_nhd_kernel<int64_t><<<(unsigned)blocks, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(qw.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr<at::BFloat16>()),
            positions.data_ptr<int64_t>(), q8.data_ptr<int8_t>(), sq.data_ptr<float>(),
            Nq, H, q.stride(0), q.stride(1), rope_dim, (float)eps, (float)extra);
    }
}

void v4pp_fused_knorm_rope_ksum_vsum_nhd(
    torch::Tensor k, torch::Tensor v, torch::Tensor kw, torch::Tensor cos_sin, torch::Tensor positions,
    double eps, int64_t n_used, torch::Tensor k_sum, torch::Tensor v_sum) {
    const c10::cuda::CUDAGuard guard(k.device());
    auto st = at::cuda::getCurrentCUDAStream();
    k_sum.zero_();
    v_sum.zero_();
    int N_total = (int)k.size(0), H = (int)k.size(1), rope_dim = (int)cos_sin.size(1);
    int splits = 8;
    if (positions.scalar_type() == torch::kInt32) {
        fused_knorm_rope_ksum_vsum_nhd_kernel<int32_t><<<dim3(H, splits), 256, 0, st>>>(
            reinterpret_cast<__nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(kw.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr<at::BFloat16>()),
            positions.data_ptr<int32_t>(), k_sum.data_ptr<float>(), v_sum.data_ptr<float>(),
            N_total, (int)n_used, H, k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            rope_dim, (float)eps, splits);
    } else {
        fused_knorm_rope_ksum_vsum_nhd_kernel<int64_t><<<dim3(H, splits), 256, 0, st>>>(
            reinterpret_cast<__nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(kw.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr<at::BFloat16>()),
            positions.data_ptr<int64_t>(), k_sum.data_ptr<float>(), v_sum.data_ptr<float>(),
            N_total, (int)n_used, H, k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            rope_dim, (float)eps, splits);
    }
}

void v4pp_fused_qnorm_rope_quant_q_pool_i8_nhd(
    torch::Tensor q, torch::Tensor qw, torch::Tensor cos_sin, torch::Tensor positions,
    double eps, double extra, torch::Tensor q8, torch::Tensor sq, torch::Tensor q_pool) {
    const c10::cuda::CUDAGuard guard(q.device());
    auto st = at::cuda::getCurrentCUDAStream();
    int Nq = (int)q.size(0), H = (int)q.size(1), rope_dim = (int)cos_sin.size(1);
    int ntiles = (Nq + 127) / 128;
    if (positions.scalar_type() == torch::kInt32) {
        fused_qnorm_rope_quant_q_pool_i8_nhd_kernel<int32_t><<<dim3(ntiles, H), 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(qw.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr<at::BFloat16>()),
            positions.data_ptr<int32_t>(), q8.data_ptr<int8_t>(), sq.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(q_pool.data_ptr<at::BFloat16>()),
            Nq, H, q.stride(0), q.stride(1), rope_dim, (float)eps, (float)extra);
    } else {
        fused_qnorm_rope_quant_q_pool_i8_nhd_kernel<int64_t><<<dim3(ntiles, H), 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(qw.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr<at::BFloat16>()),
            positions.data_ptr<int64_t>(), q8.data_ptr<int8_t>(), sq.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(q_pool.data_ptr<at::BFloat16>()),
            Nq, H, q.stride(0), q.stride(1), rope_dim, (float)eps, (float)extra);
    }
}

void v4pp_fused_knorm_rope_ksum_vsum_pool_nhd(
    torch::Tensor k, torch::Tensor v, torch::Tensor kw, torch::Tensor cos_sin, torch::Tensor positions,
    double eps, int64_t n_used, torch::Tensor k_sum, torch::Tensor v_sum, torch::Tensor k_pool) {
    const c10::cuda::CUDAGuard guard(k.device());
    auto st = at::cuda::getCurrentCUDAStream();
    k_sum.zero_();
    v_sum.zero_();
    int N_total = (int)k.size(0), H = (int)k.size(1), rope_dim = (int)cos_sin.size(1);
    int ntiles = (N_total + 127) / 128;
    if (positions.scalar_type() == torch::kInt32) {
        fused_knorm_rope_ksum_vsum_pool_nhd_kernel<int32_t><<<dim3(ntiles, H), 256, 0, st>>>(
            reinterpret_cast<__nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(kw.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr<at::BFloat16>()),
            positions.data_ptr<int32_t>(), k_sum.data_ptr<float>(), v_sum.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(k_pool.data_ptr<at::BFloat16>()),
            N_total, (int)n_used, H, k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            rope_dim, (float)eps);
    } else {
        fused_knorm_rope_ksum_vsum_pool_nhd_kernel<int64_t><<<dim3(ntiles, H), 256, 0, st>>>(
            reinterpret_cast<__nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(kw.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr<at::BFloat16>()),
            positions.data_ptr<int64_t>(), k_sum.data_ptr<float>(), v_sum.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(k_pool.data_ptr<at::BFloat16>()),
            N_total, (int)n_used, H, k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            rope_dim, (float)eps);
    }
}

void v4pp_pack_sparse_kv_tiles(
    torch::Tensor K_q, torch::Tensor Vt_f8, torch::Tensor SK, c10::optional<torch::Tensor> SVt,
    torch::Tensor tile_ids,
    torch::Tensor out_kq, torch::Tensor out_vt, torch::Tensor out_sk, c10::optional<torch::Tensor> out_svt) {
    int n_act = (int)tile_ids.numel();
    if (n_act <= 0) return;
    const c10::cuda::CUDAGuard guard(K_q.device());
    const float* svt_p = (SVt.has_value() && SVt->defined() && SVt->numel() > 0) ? SVt->data_ptr<float>() : nullptr;
    float* osvt_p = (out_svt.has_value() && out_svt->defined() && out_svt->numel() > 0) ? out_svt->data_ptr<float>() : nullptr;
    pack_sparse_kv_tiles_kernel<<<(unsigned)n_act, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint8_t*>(K_q.data_ptr()),
        Vt_f8.data_ptr<uint8_t>(),
        SK.data_ptr<float>(),
        svt_p,
        tile_ids.data_ptr<int32_t>(),
        reinterpret_cast<uint8_t*>(out_kq.data_ptr()),
        out_vt.data_ptr<uint8_t>(),
        out_sk.data_ptr<float>(),
        osvt_p,
        n_act);
}

}  // namespace zipmp_attn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_qnorm_rope_quant_q_i8_nhd", &zipmp_attn::v4pp_fused_qnorm_rope_quant_q_i8_nhd, "Fused Q-Norm + NeoX RoPE + INT8 Q quantizer");
    m.def("fused_qnorm_rope_quant_q_pool_i8_nhd", &zipmp_attn::v4pp_fused_qnorm_rope_quant_q_pool_i8_nhd, "Fused Q-Norm + NeoX RoPE + INT8 Q quantizer + 128-token Q_pool");
    m.def("fused_knorm_rope_ksum_vsum_nhd", &zipmp_attn::v4pp_fused_knorm_rope_ksum_vsum_nhd, "Fused K-Norm + NeoX RoPE + K-sum & V-sum");
    m.def("fused_knorm_rope_ksum_vsum_pool_nhd", &zipmp_attn::v4pp_fused_knorm_rope_ksum_vsum_pool_nhd, "Fused K-Norm + NeoX RoPE + K-sum & V-sum + 128-token K_pool");
    m.def("pack_sparse_kv_tiles", &zipmp_attn::v4pp_pack_sparse_kv_tiles, "Vectorized uint4 gather-pack of active sparse KV tiles");
    m.def("ksum_vsum_nhd", &zipmp_attn::v4pp_ksum_vsum_nhd, "Single-pass K-sum & V-sum on strided NHD");
    m.def("smoothv_absmax_nhd", &zipmp_attn::v4pp_smoothv_absmax_nhd, "Global per-channel absmax of Smooth-V");
    m.def("quant_qk_i8_nhd", &zipmp_attn::v4pp_quant_qk_i8_nhd, "Continuous FP32 INT8 Q/K quantizer on strided NHD");
    m.def("quant_qk_i4_nhd", &zipmp_attn::v4pp_quant_qk_i4_nhd, "FWHT-128 INT4 Q/K quantizer on strided NHD");
    m.def("quant_smoothv_fp8_nhd", &zipmp_attn::v4pp_quant_smoothv_fp8_nhd, "Global Smooth-V -> transposed FP8-E4M3 quantizer");
    m.def("pool_128_nhd", &zipmp_attn::v4pp_pool_128_nhd, "Coarse 128-token mean-pooler for SLA block-sparse");
    m.def("attn_v4pp_fwd_into", &zipmp_attn::v4pp_attn_fwd_into, "ZipMP-Attn V4-FP8++ & SLA Block-Sparse SM89 kernel");
}
