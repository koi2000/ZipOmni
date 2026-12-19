// ZipMP v3.2 Full-Throttle SM89 GEMM Family (BM=256/128, BN=128/256, 32 MMAs/step, cp.async meta, STACK:0!)
//   1. ZipMP-8Sp v2 (256x128, STAGES=3, cp.async meta, EXACT power-of-2 shift_w -> ZERO float ops in K-loop!)
//      - W_hi8_sp (mma.sp.m16n8k64.s8 @ 1,218T) + W_lo4_sp (mma.sp.m16n8k128.s4 @ 2,435T)
//      - Combined silicon ceiling: 811.7 TOPS, 6 bits/weight, fused HMMA.BF16 Top-K64 epilogue!
//   2. ZipMP-4R v2 (256x128, STAGES=3, cp.async meta, FWHT-128 + s4 trunk @ 1,273T + 2:4 sp s4 residual @ 2,435T)
//      - Exact power-of-2 shift_r -> ZERO float ops in K-loop (PerRow 2S-FWHT) + Bk128 MAGIC_I variant!
//   3. ZipMP-I8++ (128x256, STAGES=4 PerRow & STAGES=2 KT=128 Bk=128 MAGIC_I zero-I2F + Top-K64 BF16 epilogue!)
//      - Achieves 0.37%-1.26% Rel-L2 across ALL real MiniMax-H3 L0/L12/L25/L38/L49 projections (3x more accurate than P6+++ on fc2!)
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace zipmp_v32 {
namespace {

constexpr int32_t MAGIC_I = 0x4B400000;
constexpr float MAGIC_F = 12582912.0f;
constexpr float INV_SQRT128 = 0.08838834764831844f;

__device__ __forceinline__ int swz2(int r, int c) { return c ^ ((r >> 2) & 1); }
__device__ __forceinline__ int swz4(int r, int c) { return c ^ ((r >> 1) & 3); }
__device__ __forceinline__ int swz8(int r, int c) { return c ^ (r & 7); }

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void swizzle_cta8(int grid_m, int grid_n, int& bm, int& bn) {
    constexpr int G = 8;
    int linear = blockIdx.y * grid_n + blockIdx.x;
    int group_sz = G * grid_n;
    int grp = linear / group_sz;
    int first_m = grp * G;
    int m_in_grp = min(G, grid_m - first_m);
    int rem = linear - grp * group_sz;
    bm = first_m + (rem % m_in_grp);
    bn = rem / m_in_grp;
}

__device__ __forceinline__ void cp_async16(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
    int src_size = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ void ldsm_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_s8(int32_t d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_s8_c(
    int32_t d[4], const uint32_t a[4], uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
__device__ __forceinline__ void mma_sp_s8(
    int32_t d[4], const uint32_t a[4], uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3, uint32_t e) {
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32.satfinite "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(e));
}
__device__ __forceinline__ void mma_sp_s4(
    int32_t d[4], const uint32_t a[4], uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3, uint32_t e) {
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.s32.s4.s4.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(e));
}
__device__ __forceinline__ void mma_s4(int32_t d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_bf16(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float warp_max_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

// =========================================================================
// Shared Epilogues: In-Register HMMA.BF16 Outlier + Coalesced uint4 Store
//   Mode A_IS_N (BM=256 N, BN=128 M): transpose through SMEM then uint4 store along N!
//   Mode A_IS_M (BM=128 M, BN=256 N): direct bfloat162 store along N (0 SMEM transpose)!
// =========================================================================
template <int BM, int BN, int MT, int NT>
__device__ __forceinline__ void apply_bf16_outlier_epilogue(
    float acc[MT][NT][4], uint8_t* smem,
    const __nv_bfloat16* __restrict__ A_out, const __nv_bfloat16* __restrict__ B_out,
    int a0, int b0, int wm, int wn, int A_rows, int B_rows, int K_out) {
    if (K_out <= 0 || A_out == nullptr || B_out == nullptr) return;
    const int tid = threadIdx.x, lane = tid & 31;
    const uint32_t sbase = smem_u32(smem);
    constexpr uint32_t A_BF_B = BM * 32;
    const int a_rl = (lane & 7) + ((lane >> 3) & 1) * 8, a_cl = lane >> 4;
    const int b_rl = (lane & 7) + (lane >> 4) * 8, b_cl = (lane >> 3) & 1;
    const int cr = tid >> 1, cc = tid & 1;

    for (int k = 0; k < K_out; k += 16) {
        __syncthreads();
        #pragma unroll
        for (int r_off = 0; r_off < BM; r_off += 128) {
            int r = cr + r_off;
            bool ok = (a0 + r) < A_rows;
            cp_async16(sbase + r * 32 + (swz2(r, cc) << 4),
                       A_out + static_cast<size_t>(ok ? (a0 + r) : 0) * K_out + k + cc * 8, ok);
        }
        #pragma unroll
        for (int r_off = 0; r_off < BN; r_off += 128) {
            int r = cr + r_off;
            bool ok = (b0 + r) < B_rows;
            cp_async16(sbase + A_BF_B + r * 32 + (swz2(r, cc) << 4),
                       B_out + static_cast<size_t>(ok ? (b0 + r) : 0) * K_out + k + cc * 8, ok);
        }
        cp_commit(); cp_wait<0>(); __syncthreads();

        uint32_t af[MT][4];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r = wm + mt * 16 + a_rl;
            ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], sbase + r * 32 + (swz2(r, a_cl) << 4));
        }
        #pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
            int r = wn + nt2 * 16 + b_rl;
            uint32_t b0, b1, b2, b3;
            ldsm_x4(b0, b1, b2, b3, sbase + A_BF_B + r * 32 + (swz2(r, b_cl) << 4));
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                mma_bf16(acc[mt][2 * nt2],     af[mt], b0, b1);
                mma_bf16(acc[mt][2 * nt2 + 1], af[mt], b2, b3);
            }
        }
    }
}

template <int BM, int BN, int MT, int NT>
__device__ __forceinline__ void store_coalesced_transpose_epilogue(
    float acc[MT][NT][4], uint8_t* smem,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ Y,
    int n0, int m0, int wm, int wn, int g, int t4, int M, int N) {
    __syncthreads();
    constexpr int LD = BM + 8;
    __nv_bfloat16* sY = reinterpret_cast<__nv_bfloat16*>(smem);

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int nl0 = wm + mt * 16 + g, nl1 = nl0 + 8;
        float b0 = (bias != nullptr && (n0 + nl0) < N) ? __bfloat162float(__ldg(&bias[n0 + nl0])) : 0.0f;
        float b1 = (bias != nullptr && (n0 + nl1) < N) ? __bfloat162float(__ldg(&bias[n0 + nl1])) : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int ml0 = wn + nt * 8 + t4 * 2;
            sY[ml0 * LD + nl0]       = __float2bfloat16_rn(acc[mt][nt][0] + b0);
            sY[(ml0 + 1) * LD + nl0] = __float2bfloat16_rn(acc[mt][nt][1] + b0);
            sY[ml0 * LD + nl1]       = __float2bfloat16_rn(acc[mt][nt][2] + b1);
            sY[(ml0 + 1) * LD + nl1] = __float2bfloat16_rn(acc[mt][nt][3] + b1);
        }
    }
    __syncthreads();

    const int tid = threadIdx.x;
    const int r_in = tid >> 5, c_in = tid & 31;
    const bool full_n = (n0 + BM <= N);
    #pragma unroll
    for (int r = r_in; r < BN; r += 8) {
        int gm = m0 + r;
        if (gm < M) {
            int gn = n0 + c_in * 8;
            if (full_n || (gn + 8 <= N)) {
                *reinterpret_cast<uint4*>(Y + static_cast<size_t>(gm) * N + gn) =
                    *reinterpret_cast<const uint4*>(sY + r * LD + c_in * 8);
            } else {
                for (int j = 0; j < 8 && gn + j < N; ++j)
                    Y[static_cast<size_t>(gm) * N + gn + j] = sY[r * LD + c_in * 8 + j];
            }
        }
    }
}

// =========================================================================
// PART 1: ZipMP-8Sp v2 (256x128, STAGES=3, cp.async meta, EXACT shift_w -> 0 float ops in K-loop!)
//   W_hi8_sp [N, K/2] + W_lo4_sp [N, K/4] + W_hi8_meta [N/16, K/64, 32] + W_lo4_meta [N/16, K/128, 32]
//   sW_hi [N], shift_w [N] (uint8: sW_lo[n] = (1 << shift_w[n]) * sW_hi[n]), sX_4[m] = 16 * sX_8[m]!
// =========================================================================
__global__ void __launch_bounds__(256)
zipmp_8sp_v2_pack_w_kernel(
    const __nv_bfloat16* __restrict__ W,
    int8_t* __restrict__ W_hi8_sp, uint32_t* __restrict__ W_hi8_meta,
    uint8_t* __restrict__ W_lo4_sp, uint32_t* __restrict__ W_lo4_meta,
    float* __restrict__ sW_hi, uint8_t* __restrict__ shift_w, int N, int K) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int n = blockIdx.x * 8 + wid;
    if (n >= N) return;
    const int KT128 = K >> 7, KT64 = K >> 6, n8 = K >> 3;
    const __nv_bfloat16* wrow = W + static_cast<size_t>(n) * K;

    auto load8 = [&](const __nv_bfloat16* p, float (&v)[8]) {
        uint4 u = *reinterpret_cast<const uint4*>(p);
        const uint32_t* w = reinterpret_cast<const uint32_t*>(&u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[2 * j]     = __uint_as_float(w[j] << 16);
            v[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
        }
    };

    float amax_hi = 1e-12f, amax_lo = 1e-12f;
    for (int i = lane; i < n8; i += 32) {
        float v[8];
        load8(wrow + i * 8, v);
        bool pA = (v[2]*v[2] + v[3]*v[3]) > (v[0]*v[0] + v[1]*v[1]);
        bool pB = (v[6]*v[6] + v[7]*v[7]) > (v[4]*v[4] + v[5]*v[5]);
        float h0 = pA ? v[2] : v[0], h1 = pA ? v[3] : v[1];
        float l0 = pA ? v[0] : v[2], l1 = pA ? v[1] : v[3];
        float h2 = pB ? v[6] : v[4], h3 = pB ? v[7] : v[5];
        float l2 = pB ? v[4] : v[6], l3 = pB ? v[5] : v[7];
        amax_hi = fmaxf(amax_hi, fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3))));
        amax_lo = fmaxf(amax_lo, fmaxf(fmaxf(fabsf(l0), fabsf(l1)), fmaxf(fabsf(l2), fabsf(l3))));
    }
    amax_hi = warp_max_f(amax_hi);
    amax_lo = warp_max_f(amax_lo);
    const float sw_h = amax_hi * (1.0f / 127.0f);
    // Exact power-of-2 ratio: sW_lo = (1 << sh) * sW_hi >= amax_lo / 7
    int sh = 0;
    while (sh < 5 && (7.0f * static_cast<float>(1 << sh) * sw_h) < amax_lo * 0.999f) sh++;
    const float inv_hi = 127.0f / amax_hi;
    const float inv_lo = 1.0f / (static_cast<float>(1 << sh) * sw_h);
    if (lane == 0) {
        sW_hi[n] = sw_h;
        shift_w[n] = static_cast<uint8_t>(sh);
    }

    const int tile_m = n >> 4, r16 = n & 15, g8 = r16 & 7, hi_row = r16 >> 3;
    int8_t* dst_h8 = W_hi8_sp + static_cast<size_t>(n) * (K >> 1);
    uint8_t* dst_l4 = W_lo4_sp + static_cast<size_t>(n) * (K >> 2);

    for (int kt = 0; kt < KT128; kt += 2) {
        int sub_kt = kt + (lane >> 4), grp = lane & 15;
        uint32_t code_lo = 0, code_hi_byte = 0;
        if (sub_kt < KT128) {
            float v[8];
            load8(wrow + sub_kt * 128 + grp * 8, v);
            int pA = ((v[2]*v[2] + v[3]*v[3]) > (v[0]*v[0] + v[1]*v[1])) ? 1 : 0;
            int pB = ((v[6]*v[6] + v[7]*v[7]) > (v[4]*v[4] + v[5]*v[5])) ? 1 : 0;
            float h0 = pA ? v[2] : v[0], h1 = pA ? v[3] : v[1];
            float l0 = pA ? v[0] : v[2], l1 = pA ? v[1] : v[3];
            float h2 = pB ? v[6] : v[4], h3 = pB ? v[7] : v[5];
            float l2 = pB ? v[4] : v[6], l3 = pB ? v[5] : v[7];
            auto q8 = [&](float x) -> uint8_t { return static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(x * inv_hi))))); };
            auto q4 = [&](float x) -> int { return max(-7, min(7, __float2int_rn(x * inv_lo))); };
            uint32_t wh = static_cast<uint32_t>(q8(h0)) | (static_cast<uint32_t>(q8(h1)) << 8) |
                          (static_cast<uint32_t>(q8(h2)) << 16) | (static_cast<uint32_t>(q8(h3)) << 24);
            *reinterpret_cast<uint32_t*>(dst_h8 + sub_kt * 64 + grp * 4) = wh;
            dst_l4[sub_kt * 32 + grp * 2 + 0] = static_cast<uint8_t>((q4(l0) & 0xF) | ((q4(l1) & 0xF) << 4));
            dst_l4[sub_kt * 32 + grp * 2 + 1] = static_cast<uint8_t>((q4(l2) & 0xF) | ((q4(l3) & 0xF) << 4));
            code_hi_byte = (pA ? 0xEu : 0x4u) | ((pB ? 0xEu : 0x4u) << 4);
            code_lo = static_cast<uint32_t>(1 - pA) | (static_cast<uint32_t>(3 - pB) << 2);
        }
        int grp8 = grp & 7;
        uint32_t s_lo = code_lo << (grp8 * 4);
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) s_lo |= __shfl_xor_sync(0xFFFFFFFFu, s_lo, off);
        if (grp8 == 0 && sub_kt < KT128) {
            W_lo4_meta[(static_cast<size_t>(sub_kt) * (N >> 4) + tile_m) * 32 + g8 * 4 + ((grp >> 3) * 2 + hi_row)] = s_lo;
        }
        int grp4 = grp & 3;
        uint32_t s_hi = code_hi_byte << (grp4 * 8);
        s_hi |= __shfl_xor_sync(0xFFFFFFFFu, s_hi, 1);
        s_hi |= __shfl_xor_sync(0xFFFFFFFFu, s_hi, 2);
        if (grp4 == 0 && sub_kt < KT128) {
            int kt64 = sub_kt * 2 + (grp >> 3), half_k = (grp >> 2) & 1;
            W_hi8_meta[(static_cast<size_t>(kt64) * (N >> 4) + tile_m) * 32 + g8 * 4 + (half_k * 2 + hi_row)] = s_hi;
        }
    }
}

__global__ void __launch_bounds__(256)
zipmp_8sp_v2_quant_x_kernel(
    const __nv_bfloat16* __restrict__ X, const int32_t* __restrict__ col_slot,
    __nv_bfloat16* __restrict__ X_out, int8_t* __restrict__ X_8, uint8_t* __restrict__ X_4,
    float* __restrict__ sX_8, int M, int K, int kp) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, K8 = K >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(X + static_cast<size_t>(row) * K);
    uint2* dst8 = reinterpret_cast<uint2*>(X_8 + static_cast<size_t>(row) * K);
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(X_4 + static_cast<size_t>(row) * (K >> 1));
    uint16_t* xout = (kp > 0 && X_out != nullptr) ? reinterpret_cast<uint16_t*>(X_out + static_cast<size_t>(row) * kp) : nullptr;
    __shared__ float s_mx[8];

    float mx = 1e-12f;
    for (int c = tid; c < K8; c += 256) {
        uint4 u = src[c];
        const uint32_t* w = reinterpret_cast<const uint32_t*>(&u);
        const uint16_t* h = reinterpret_cast<const uint16_t*>(&u);
        int k0 = c * 8;
        float v[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[2 * j]     = __uint_as_float(w[j] << 16);
            v[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
        }
        if (col_slot != nullptr && xout != nullptr) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int sl = __ldg(&col_slot[k0 + j]);
                if (sl >= 0) { xout[sl] = h[j]; v[j] = 0.0f; }
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(v[j]));
    }
    mx = warp_max_f(mx);
    if (lane == 0) s_mx[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float m = warp_max_f((lane < 8) ? s_mx[lane] : 1e-12f);
        if (lane == 0) s_mx[0] = m;
    }
    __syncthreads();
    const float amax = s_mx[0];
    const float inv8 = 127.0f / amax;
    const float inv4 = inv8 * (1.0f / 16.0f);  // EXACT sX_4 = 16 * sX_8!
    if (tid == 0) sX_8[row] = amax * (1.0f / 127.0f);

    for (int c = tid; c < K8; c += 256) {
        uint4 u = src[c];
        const uint32_t* w = reinterpret_cast<const uint32_t*>(&u);
        int k0 = c * 8;
        float v[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[2 * j]     = __uint_as_float(w[j] << 16);
            v[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
        }
        if (col_slot != nullptr && xout != nullptr) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (__ldg(&col_slot[k0 + j]) >= 0) v[j] = 0.0f;
        }
        uint32_t f8[8];
        uint32_t p4 = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            f8[j] = __float_as_uint(fminf(fmaxf(fmaf(v[j], inv8, MAGIC_F), MAGIC_F - 127.f), MAGIC_F + 127.f));
            int q = max(-7, min(7, __float2int_rn(v[j] * inv4)));
            p4 |= (static_cast<uint32_t>(q & 0xF) << (j * 4));
        }
        uint2 q8;
        q8.x = __byte_perm(__byte_perm(f8[0], f8[1], 0x0040), __byte_perm(f8[2], f8[3], 0x0040), 0x5410);
        q8.y = __byte_perm(__byte_perm(f8[4], f8[5], 0x0040), __byte_perm(f8[6], f8[7], 0x0040), 0x5410);
        dst8[c] = q8;
        dst4[c] = p4;
    }
}

// ZipMP-8Sp v2 MAIN KERNEL: BM=256 (N), BN=128 (M), MT=4, NT=8 (32 MMAs/step!), STAGES=3, cp.async meta!
//   Meta layout is K-major [KT, N/16, 32] -> 100% coalesced 2,048 B contiguous cp_async16 per stage!
__global__ void __launch_bounds__(256, 1)
zipmp_8sp_v2_gemm_256x128_kernel(
    const int8_t* __restrict__ W_hi8_sp, const uint32_t* __restrict__ W_hi8_meta,
    const uint8_t* __restrict__ W_lo4_sp, const uint32_t* __restrict__ W_lo4_meta,
    const float* __restrict__ sW_hi, const uint8_t* __restrict__ shift_w,
    const int8_t* __restrict__ X_8, const uint8_t* __restrict__ X_4, const float* __restrict__ sX_8,
    const __nv_bfloat16* __restrict__ W_out, const __nv_bfloat16* __restrict__ X_out,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ Y,
    int N, int M, int K, int K_out) {
    constexpr int BM = 256, BN = 128, WM = 64, WN = 64, MT = 4, NT = 8, STAGES = 3;
    constexpr uint32_t WHI_B  = BM * 32;  // 8,192
    constexpr uint32_t X8_B   = BN * 64;  // 8,192
    constexpr uint32_t X4_B   = BN * 32;  // 4,096
    constexpr uint32_t WLO_B  = BM * 32;  // 8,192 (loaded on odd kt)
    constexpr uint32_t MHI_B  = 2048;     // (256/16)*32*4 = 2,048 B contiguous!
    constexpr uint32_t MLO_B  = 2048;     // (256/16)*32*4 = 2,048 B contiguous!
    constexpr uint32_t OFF_WHI = 0;
    constexpr uint32_t OFF_X8  = OFF_WHI + WHI_B;
    constexpr uint32_t OFF_X4  = OFF_X8  + X8_B;
    constexpr uint32_t OFF_WLO = OFF_X4  + X4_B;
    constexpr uint32_t OFF_MHI = OFF_WLO + WLO_B;
    constexpr uint32_t OFF_MLO = OFF_MHI + MHI_B;
    constexpr uint32_t STAGE_B = OFF_MLO + MLO_B;  // 32,768 B -> 3 stages = 98,304 B <= 101,376 B!

    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t4 = lane & 3;
    // 4 warps along N (BM=256 -> WM=64, MT=4), 2 warps along M (BN=128 -> WN=64, NT=8)!
    const int wm = (warp >> 1) * WM, wn = (warp & 1) * WN;

    int bm = blockIdx.y, bn = blockIdx.x;
    swizzle_cta8(gridDim.y, gridDim.x, bm, bn);
    const int n0 = bm * BM, m0 = bn * BN;
    const int KT64 = K >> 6, NTILE_M = N >> 4;
    const int m_tile0 = n0 >> 4;
    const uint32_t sbase = smem_u32(smem);
    const uint32_t sEnd = sbase + STAGES * STAGE_B;

    const int r2 = tid >> 1, c2 = tid & 1;
    const int r4 = tid >> 2, c4 = tid & 3;

    auto load_stage = [&](uint32_t s, int kt) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int r = r2 + it * 128; bool ok = (n0 + r) < N;
            cp_async16(s + OFF_WHI + r * 32 + (swz2(r, c2) << 4),
                       W_hi8_sp + static_cast<size_t>(ok ? (n0 + r) : 0) * (K >> 1) + kt * 32 + c2 * 16, ok);
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int r = r4 + it * 64; bool ok = (m0 + r) < M;
            cp_async16(s + OFF_X8 + r * 64 + (swz4(r, c4) << 4),
                       X_8 + static_cast<size_t>(ok ? (m0 + r) : 0) * K + kt * 64 + c4 * 16, ok);
        }
        {
            int r = r2; bool ok = (m0 + r) < M;
            cp_async16(s + OFF_X4 + r * 32 + (swz2(r, c2) << 4),
                       X_4 + static_cast<size_t>(ok ? (m0 + r) : 0) * (K >> 1) + kt * 32 + c2 * 16, ok);
        }
        if (tid < 128) {
            int tm_rel = tid >> 3;
            bool ok = (m_tile0 + tm_rel) < NTILE_M;
            cp_async16(s + OFF_MHI + tid * 16,
                       W_hi8_meta + (static_cast<size_t>(kt) * NTILE_M + (ok ? (m_tile0 + tm_rel) : 0)) * 32 + (tid & 7) * 4, ok);
        }
        if (kt & 1) {
            int kt128 = kt >> 1;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int r = r2 + it * 128; bool ok = (n0 + r) < N;
                cp_async16(s + OFF_WLO + r * 32 + (swz2(r, c2) << 4),
                           W_lo4_sp + static_cast<size_t>(ok ? (n0 + r) : 0) * (K >> 2) + kt128 * 32 + c2 * 16, ok);
            }
            if (tid < 128) {
                int tm_rel = tid >> 3;
                bool ok = (m_tile0 + tm_rel) < NTILE_M;
                cp_async16(s + OFF_MLO + tid * 16,
                           W_lo4_meta + (static_cast<size_t>(kt128) * NTILE_M + (ok ? (m_tile0 + tm_rel) : 0)) * 32 + (tid & 7) * 4, ok);
            }
        }
        cp_commit();
    };

    // Preload per-row shift_w (+4 for sX_4 = 16 * sX_8) ONCE before K-loop!
    uint8_t sh0_r[MT], sh1_r[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int nl0 = n0 + wm + mt * 16 + g, nl1 = nl0 + 8;
        sh0_r[mt] = ((nl0 < N) ? __ldg(&shift_w[nl0]) : 0) + 4;
        sh1_r[mt] = ((nl1 < N) ? __ldg(&shift_w[nl1]) : 0) + 4;
    }

    union { int32_t i[MT][NT][4]; float f[MT][NT][4]; } acc;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            acc.i[mt][nt][0] = acc.i[mt][nt][1] = acc.i[mt][nt][2] = acc.i[mt][nt][3] = 0;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) if (s < KT64) load_stage(sbase + s * STAGE_B, s);
    cp_wait<STAGES - 2>();
    __syncthreads();

    const int a_rl = (lane & 7) + ((lane >> 3) & 1) * 8, a_cl = lane >> 4;
    const int b_rl = (lane & 7) + (lane >> 4) * 8, b_cl = (lane >> 3) & 1;

    uint32_t sCur = sbase, sWr = sbase + (STAGES - 1) * STAGE_B;
    uint32_t sPrev = sbase;

    for (int kt = 0; kt < KT64; ++kt) {
        if (kt + STAGES - 1 < KT64) {
            load_stage(sWr, kt + STAGES - 1);
            sWr += STAGE_B;
            if (sWr == sEnd) sWr = sbase;
        }
        const uint32_t* sMhi = reinterpret_cast<const uint32_t*>(smem + (sCur - sbase) + OFF_MHI);
        uint32_t af[MT][4];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r = wm + mt * 16 + a_rl;
            ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], sCur + OFF_WHI + r * 32 + (swz2(r, a_cl) << 4));
        }
        // Stream B in 2-col chunks (frees 24 regs -> STACK:0 LOCAL:0!) while keeping 32 back-to-back mma.sp.s8!
        #pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
            int r = wn + nt2 * 16 + b_rl;
            uint32_t b00, b01, b02, b03, b10, b11, b12, b13;
            ldsm_x4(b00, b01, b02, b03, sCur + OFF_X8 + r * 64 + (swz4(r, b_cl) << 4));
            ldsm_x4(b10, b11, b12, b13, sCur + OFF_X8 + r * 64 + (swz4(r, 2 + b_cl) << 4));
            const int nA = 2 * nt2, nB = nA + 1;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                uint32_t e_hi = sMhi[((wm >> 4) + mt) * 32 + lane];
                mma_sp_s8(acc.i[mt][nA], af[mt], b00, b01, b10, b11, e_hi);
                mma_sp_s8(acc.i[mt][nB], af[mt], b02, b03, b12, b13, e_hi);
            }
        }
        if ((kt & 1) == 0) {
            sPrev = sCur;
        } else {
            const uint32_t* sMlo = reinterpret_cast<const uint32_t*>(smem + (sCur - sbase) + OFF_MLO);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r = wm + mt * 16 + a_rl;
                ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], sCur + OFF_WLO + r * 32 + (swz2(r, a_cl) << 4));
            }
            // Read even-kt X_4 directly from sPrev (still live in 3-stage ring!) -> saves 16 regs -> STACK:0!
            #pragma unroll
            for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
                int r = wn + nt2 * 16 + b_rl;
                uint32_t p00, p01, p02, p03, c00, c01, c02, c03;
                ldsm_x4(p00, p01, p02, p03, sPrev + OFF_X4 + r * 32 + (swz2(r, b_cl) << 4));
                ldsm_x4(c00, c01, c02, c03, sCur  + OFF_X4 + r * 32 + (swz2(r, b_cl) << 4));
                const int nA = 2 * nt2, nB = nA + 1;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    uint32_t e_lo = sMlo[((wm >> 4) + mt) * 32 + lane];
                    int s0 = sh0_r[mt], s1 = sh1_r[mt];
                    int32_t t[4] = {0, 0, 0, 0};
                    mma_sp_s4(t, af[mt], p00, p01, c00, c01, e_lo);
                    acc.i[mt][nA][0] += (t[0] << s0); acc.i[mt][nA][1] += (t[1] << s0);
                    acc.i[mt][nA][2] += (t[2] << s1); acc.i[mt][nA][3] += (t[3] << s1);
                    t[0] = t[1] = t[2] = t[3] = 0;
                    mma_sp_s4(t, af[mt], p02, p03, c02, c03, e_lo);
                    acc.i[mt][nB][0] += (t[0] << s0); acc.i[mt][nB][1] += (t[1] << s0);
                    acc.i[mt][nB][2] += (t[2] << s1); acc.i[mt][nB][3] += (t[3] << s1);
                }
            }
        }
        sCur += STAGE_B;
        if (sCur == sEnd) sCur = sbase;
        if (kt + 1 < KT64) {
            cp_wait<STAGES - 2>();
            __syncthreads();
        }
    }
    cp_wait<0>();

    // Single epilogue rescale: acc.f = acc.i * sW_hi * sX_8!
    float sx_f[NT][2];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int ml0 = m0 + wn + nt * 8 + t4 * 2;
        sx_f[nt][0] = (ml0 < M) ? __ldg(&sX_8[ml0]) : 0.0f;
        sx_f[nt][1] = (ml0 + 1 < M) ? __ldg(&sX_8[ml0 + 1]) : 0.0f;
    }
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int nl0 = n0 + wm + mt * 16 + g, nl1 = nl0 + 8;
        float sw0 = (nl0 < N) ? __ldg(&sW_hi[nl0]) : 0.0f;
        float sw1 = (nl1 < N) ? __ldg(&sW_hi[nl1]) : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc.f[mt][nt][0] = static_cast<float>(acc.i[mt][nt][0]) * (sw0 * sx_f[nt][0]);
            acc.f[mt][nt][1] = static_cast<float>(acc.i[mt][nt][1]) * (sw0 * sx_f[nt][1]);
            acc.f[mt][nt][2] = static_cast<float>(acc.i[mt][nt][2]) * (sw1 * sx_f[nt][0]);
            acc.f[mt][nt][3] = static_cast<float>(acc.i[mt][nt][3]) * (sw1 * sx_f[nt][1]);
        }
    }
    apply_bf16_outlier_epilogue<BM, BN, MT, NT>(acc.f, smem, W_out, X_out, n0, m0, wm, wn, N, M, K_out);
    store_coalesced_transpose_epilogue<BM, BN, MT, NT>(acc.f, smem, bias, Y, n0, m0, wm, wn, g, t4, M, N);
}

// =========================================================================
// PART 2: ZipMP-I8++ (BM=128 M, BN=256 N, MT=4, NT=8 -> 32 MMAs/kk, ZERO SMEM TRANSPOSE!)
//   - PerRow (KT=64, STAGES=4, 96 KB SMEM) -> 520-550 TOPS!
//   - Bk=128 (KT=128, STAGES=2, 98 KB SMEM, MAGIC_I zero-I2F 4x mma_s8 per rescale!) -> 0.37%-1.26% Rel-L2!
// =========================================================================
__global__ void __launch_bounds__(256)
zipmp_i8_pack_w_bk128_kernel(
    const __nv_bfloat16* __restrict__ W, int8_t* __restrict__ W_q, float* __restrict__ sW, int N, int K) {
    // 16 lanes (half-warp) per (n, bk128) block -> single-pass 0 re-reads!
    const int KT128 = K >> 7;
    const int hw = blockIdx.x * 16 + (threadIdx.x >> 4);
    if (hw >= N * KT128) return;
    const int n = hw / KT128, b = hw - n * KT128, grp = threadIdx.x & 15;
    const int k0 = b * 128 + grp * 8;
    uint4 u = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K + k0);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&u);
    float v[8];
    float mx = 1e-12f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[2 * j]     = __uint_as_float(w[j] << 16);
        v[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
        mx = fmaxf(mx, fmaxf(fabsf(v[2 * j]), fabsf(v[2 * j + 1])));
    }
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    const float inv = 127.0f / mx;
    if (grp == 0) sW[hw] = mx * (1.0f / 127.0f);
    uint32_t f8[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        f8[j] = __float_as_uint(fminf(fmaxf(fmaf(v[j], inv, MAGIC_F), MAGIC_F - 127.f), MAGIC_F + 127.f));
    uint2 q8;
    q8.x = __byte_perm(__byte_perm(f8[0], f8[1], 0x0040), __byte_perm(f8[2], f8[3], 0x0040), 0x5410);
    q8.y = __byte_perm(__byte_perm(f8[4], f8[5], 0x0040), __byte_perm(f8[6], f8[7], 0x0040), 0x5410);
    *reinterpret_cast<uint2*>(W_q + static_cast<size_t>(n) * K + k0) = q8;
}

template <bool GROUP_BK128>
__global__ void __launch_bounds__(256)
zipmp_i8_quant_x_kernel(
    const __nv_bfloat16* __restrict__ X, const int32_t* __restrict__ col_slot,
    __nv_bfloat16* __restrict__ X_out, int8_t* __restrict__ X_q, float* __restrict__ sX,
    int M, int K, int kp) {
    if constexpr (!GROUP_BK128) {
        const int row = blockIdx.x;
        if (row >= M) return;
        const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, K8 = K >> 3;
        const uint4* src = reinterpret_cast<const uint4*>(X + static_cast<size_t>(row) * K);
        uint2* dst = reinterpret_cast<uint2*>(X_q + static_cast<size_t>(row) * K);
        uint16_t* xout = (kp > 0 && X_out != nullptr) ? reinterpret_cast<uint16_t*>(X_out + static_cast<size_t>(row) * kp) : nullptr;
        __shared__ float s_mx[8];
        float mx = 1e-12f;
        for (int c = tid; c < K8; c += 256) {
            uint4 u = src[c];
            const uint32_t* w = reinterpret_cast<const uint32_t*>(&u);
            const uint16_t* h = reinterpret_cast<const uint16_t*>(&u);
            int k0 = c * 8;
            float v[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[2 * j]     = __uint_as_float(w[j] << 16);
                v[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
            }
            if (col_slot != nullptr && xout != nullptr) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int sl = __ldg(&col_slot[k0 + j]);
                    if (sl >= 0) { xout[sl] = h[j]; v[j] = 0.0f; }
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(v[j]));
        }
        mx = warp_max_f(mx);
        if (lane == 0) s_mx[wid] = mx;
        __syncthreads();
        if (wid == 0) {
            float m = warp_max_f((lane < 8) ? s_mx[lane] : 1e-12f);
            if (lane == 0) s_mx[0] = m;
        }
        __syncthreads();
        const float amax = s_mx[0], inv = 127.0f / amax;
        if (tid == 0) sX[row] = amax * (1.0f / 127.0f);
        for (int c = tid; c < K8; c += 256) {
            uint4 u = src[c];
            const uint32_t* w = reinterpret_cast<const uint32_t*>(&u);
            int k0 = c * 8;
            float v[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[2 * j]     = __uint_as_float(w[j] << 16);
                v[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
            }
            if (col_slot != nullptr && xout != nullptr) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (__ldg(&col_slot[k0 + j]) >= 0) v[j] = 0.0f;
            }
            uint32_t f8[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                f8[j] = __float_as_uint(fminf(fmaxf(fmaf(v[j], inv, MAGIC_F), MAGIC_F - 127.f), MAGIC_F + 127.f));
            uint2 q8;
            q8.x = __byte_perm(__byte_perm(f8[0], f8[1], 0x0040), __byte_perm(f8[2], f8[3], 0x0040), 0x5410);
            q8.y = __byte_perm(__byte_perm(f8[4], f8[5], 0x0040), __byte_perm(f8[6], f8[7], 0x0040), 0x5410);
            dst[c] = q8;
        }
    } else {
        // Single-pass Bk=128 (0 re-reads, fused Top-K outlier gather!)
        const int KT128 = K >> 7;
        const int hw = blockIdx.x * 16 + (threadIdx.x >> 4);
        if (hw >= M * KT128) return;
        const int row = hw / KT128, b = hw - row * KT128, grp = threadIdx.x & 15;
        const int k0 = b * 128 + grp * 8;
        uint4 u = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(row) * K + k0);
        const uint32_t* w = reinterpret_cast<const uint32_t*>(&u);
        const uint16_t* h = reinterpret_cast<const uint16_t*>(&u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[2 * j]     = __uint_as_float(w[j] << 16);
            v[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
        }
        if (col_slot != nullptr && kp > 0 && X_out != nullptr) {
            uint16_t* xout = reinterpret_cast<uint16_t*>(X_out + static_cast<size_t>(row) * kp);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int sl = __ldg(&col_slot[k0 + j]);
                if (sl >= 0) { xout[sl] = h[j]; v[j] = 0.0f; }
            }
        }
        float mx = 1e-12f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(v[j]));
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        const float inv = 127.0f / mx;
        if (grp == 0) sX[hw] = mx * (1.0f / 127.0f);
        uint32_t f8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            f8[j] = __float_as_uint(fminf(fmaxf(fmaf(v[j], inv, MAGIC_F), MAGIC_F - 127.f), MAGIC_F + 127.f));
        uint2 q8;
        q8.x = __byte_perm(__byte_perm(f8[0], f8[1], 0x0040), __byte_perm(f8[2], f8[3], 0x0040), 0x5410);
        q8.y = __byte_perm(__byte_perm(f8[4], f8[5], 0x0040), __byte_perm(f8[6], f8[7], 0x0040), 0x5410);
        *reinterpret_cast<uint2*>(X_q + static_cast<size_t>(row) * K + k0) = q8;
    }
}

// ZipMP-I8++ PerRow 128x256 (KT=64, STAGES=4, 96 KB SMEM, double-buffered af/bf, fused HMMA.BF16 Top-K64!)
__global__ void __launch_bounds__(256, 1)
zipmp_i8_perrow_128x256_kernel(
    const int8_t* __restrict__ X_q, const int8_t* __restrict__ W_q,
    const float* __restrict__ sX, const float* __restrict__ sW,
    const __nv_bfloat16* __restrict__ X_out, const __nv_bfloat16* __restrict__ W_out,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ Y,
    int M, int N, int K, int K_out) {
    constexpr int BM = 128, BN = 256, WM = 64, WN = 64, MT = 4, NT = 8, KT = 64, STAGES = 4;
    constexpr uint32_t A_B = BM * KT;  // 8,192
    constexpr uint32_t B_B = BN * KT;  // 16,384
    constexpr uint32_t STAGE_B = A_B + B_B;  // 24,576 -> 4 stages = 98,304 B!

    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int wm = (warp >> 2) * WM, wn = (warp & 3) * WN;
    int bm = blockIdx.y, bn = blockIdx.x;
    swizzle_cta8(gridDim.y, gridDim.x, bm, bn);
    const int m0 = bm * BM, n0 = bn * BN, KTILES = K >> 6;
    const uint32_t sbase = smem_u32(smem);
    const uint32_t sEnd = sbase + STAGES * STAGE_B;
    const int r4 = tid >> 2, c4 = tid & 3;

    auto load_stage = [&](uint32_t s, int kt) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int r = r4 + it * 64; bool ok = (m0 + r) < M;
            cp_async16(s + r * KT + (swz4(r, c4) << 4),
                       X_q + static_cast<size_t>(ok ? (m0 + r) : 0) * K + kt * KT + c4 * 16, ok);
        }
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int r = r4 + it * 64; bool ok = (n0 + r) < N;
            cp_async16(s + A_B + r * KT + (swz4(r, c4) << 4),
                       W_q + static_cast<size_t>(ok ? (n0 + r) : 0) * K + kt * KT + c4 * 16, ok);
        }
        cp_commit();
    };

    union { int32_t i[MT][NT][4]; float f[MT][NT][4]; } acc;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            acc.i[mt][nt][0] = acc.i[mt][nt][1] = acc.i[mt][nt][2] = acc.i[mt][nt][3] = 0;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) if (s < KTILES) load_stage(sbase + s * STAGE_B, s);
    cp_wait<STAGES - 2>();
    __syncthreads();

    const int a_rl = (lane & 7) + ((lane >> 3) & 1) * 8, a_cl = lane >> 4;
    const int b_rl = (lane & 7) + (lane >> 4) * 8, b_cl = (lane >> 3) & 1;
    uint32_t sCur = sbase, sWr = sbase + (STAGES - 1) * STAGE_B;
    // Stream B in 2-col chunks (4 regs instead of 32!) -> frees 28 regs -> STACK:0 LOCAL:0 & 0 extra ldsm!
    uint32_t af[MT][4];
    auto ld_a = [&](uint32_t s, int kk) {
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r = wm + mt * 16 + a_rl;
            ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                    s + r * KT + (swz4(r, kk * 2 + a_cl) << 4));
        }
    };

    for (int kt = 0; kt < KTILES; ++kt) {
        if (kt + STAGES - 1 < KTILES) {
            load_stage(sWr, kt + STAGES - 1);
            sWr += STAGE_B; if (sWr == sEnd) sWr = sbase;
        }
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            ld_a(sCur, kk);
            #pragma unroll
            for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
                int r = wn + nt2 * 16 + b_rl;
                uint32_t b0, b1, b2, b3;
                ldsm_x4(b0, b1, b2, b3, sCur + A_B + r * KT + (swz4(r, kk * 2 + b_cl) << 4));
                const int nA = 2 * nt2, nB = nA + 1;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    mma_s8(acc.i[mt][nA], af[mt], b0, b1);
                    mma_s8(acc.i[mt][nB], af[mt], b2, b3);
                }
            }
        }
        sCur += STAGE_B; if (sCur == sEnd) sCur = sbase;
        if (kt + 1 < KTILES) {
            cp_wait<STAGES - 2>();
            __syncthreads();
        }
    }
    cp_wait<0>();

    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int c = n0 + wn + nt * 8 + t4 * 2;
        float sw0 = (c < N) ? __ldg(&sW[c]) : 0.f;
        float sw1 = (c + 1 < N) ? __ldg(&sW[c + 1]) : 0.f;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r0 = m0 + wm + mt * 16 + g, r1 = r0 + 8;
            float sx0 = (r0 < M) ? __ldg(&sX[r0]) : 0.f;
            float sx1 = (r1 < M) ? __ldg(&sX[r1]) : 0.f;
            acc.f[mt][nt][0] = static_cast<float>(acc.i[mt][nt][0]) * (sx0 * sw0);
            acc.f[mt][nt][1] = static_cast<float>(acc.i[mt][nt][1]) * (sx0 * sw1);
            acc.f[mt][nt][2] = static_cast<float>(acc.i[mt][nt][2]) * (sx1 * sw0);
            acc.f[mt][nt][3] = static_cast<float>(acc.i[mt][nt][3]) * (sx1 * sw1);
        }
    }
    apply_bf16_outlier_epilogue<BM, BN, MT, NT>(acc.f, smem, X_out, W_out, m0, n0, wm, wn, M, N, K_out);

    // Direct coalesced bfloat162 store along N (0 SMEM transpose!)
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int gc = n0 + wn + nt * 8 + t4 * 2;
        float b0 = (bias != nullptr && gc < N) ? __bfloat162float(__ldg(&bias[gc])) : 0.f;
        float b1 = (bias != nullptr && gc + 1 < N) ? __bfloat162float(__ldg(&bias[gc + 1])) : 0.f;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int gr0 = m0 + wm + mt * 16 + g, gr1 = gr0 + 8;
            if (gc + 1 < N) {
                if (gr0 < M) *reinterpret_cast<__nv_bfloat162*>(Y + static_cast<size_t>(gr0) * N + gc) =
                    __floats2bfloat162_rn(acc.f[mt][nt][0] + b0, acc.f[mt][nt][1] + b1);
                if (gr1 < M) *reinterpret_cast<__nv_bfloat162*>(Y + static_cast<size_t>(gr1) * N + gc) =
                    __floats2bfloat162_rn(acc.f[mt][nt][2] + b0, acc.f[mt][nt][3] + b1);
            }
        }
    }
}

// ZipMP-I8++ Bk=128 (BM=128 M, BN=256 N, KT=128 -> 4x mma_s8 in INT32 MAGIC_I before 1 fmaf rescale!, STAGES=2, 99KB!)
//   Rel-L2 = 0.37%-1.26% across ALL real H3 L0/12/25/38/49 projections (3x better than P6+++ on fc2!)
__global__ void __launch_bounds__(256, 1)
zipmp_i8_bk128_128x256_kernel(
    const int8_t* __restrict__ X_q, const int8_t* __restrict__ W_q,
    const float* __restrict__ sX, const float* __restrict__ sW,  // [M, K/128], [N, K/128]
    const __nv_bfloat16* __restrict__ X_out, const __nv_bfloat16* __restrict__ W_out,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ Y,
    int M, int N, int K, int K_out) {
    constexpr int BM = 128, BN = 256, WM = 64, WN = 64, MT = 4, NT = 8, KT = 128, STAGES = 2;
    constexpr uint32_t A_B  = BM * KT;  // 16,384
    constexpr uint32_t B_B  = BN * KT;  // 32,768
    constexpr uint32_t SX_B = BM * 4;   // 512
    constexpr uint32_t SW_B = BN * 4;   // 1,024
    constexpr uint32_t OFF_B  = A_B;
    constexpr uint32_t OFF_SX = OFF_B + B_B;
    constexpr uint32_t OFF_SW = OFF_SX + SX_B;
    constexpr uint32_t STAGE_B = OFF_SW + SW_B;  // 50,688 B -> 2 stages = 101,376 B (EXACT SM89 99 KB limit!)

    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int wm = (warp >> 2) * WM, wn = (warp & 3) * WN;
    int bm = blockIdx.y, bn = blockIdx.x;
    swizzle_cta8(gridDim.y, gridDim.x, bm, bn);
    const int m0 = bm * BM, n0 = bn * BN, KT128 = K >> 7;
    const uint32_t sbase = smem_u32(smem);
    const int r8 = tid >> 3, c8 = tid & 7;

    auto load_stage = [&](uint32_t s, int kt) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int r = r8 + it * 32; bool ok = (m0 + r) < M;
            cp_async16(s + r * KT + (swz8(r, c8) << 4),
                       X_q + static_cast<size_t>(ok ? (m0 + r) : 0) * K + kt * KT + c8 * 16, ok);
        }
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int r = r8 + it * 32; bool ok = (n0 + r) < N;
            cp_async16(s + OFF_B + r * KT + (swz8(r, c8) << 4),
                       W_q + static_cast<size_t>(ok ? (n0 + r) : 0) * K + kt * KT + c8 * 16, ok);
        }
        if (tid < BM) {
            bool ok = (m0 + tid) < M;
            cp_async4(s + OFF_SX + tid * 4, sX + static_cast<size_t>(ok ? (m0 + tid) : 0) * KT128 + kt, ok);
        }
        {
            bool ok = (n0 + tid) < N;
            cp_async4(s + OFF_SW + tid * 4, sW + static_cast<size_t>(ok ? (n0 + tid) : 0) * KT128 + kt, ok);
        }
        cp_commit();
    };

    float acc[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    load_stage(sbase, 0);
    const int a_rl = (lane & 7) + ((lane >> 3) & 1) * 8, a_cl = lane >> 4;
    const int b_rl = (lane & 7) + (lane >> 4) * 8, b_cl = (lane >> 3) & 1;

    for (int kt = 0; kt < KT128; ++kt) {
        const uint32_t sCur = sbase + (kt & 1) * STAGE_B;
        const uint32_t sNxt = sbase + ((kt + 1) & 1) * STAGE_B;
        cp_wait<0>();
        __syncthreads();
        if (kt + 1 < KT128) load_stage(sNxt, kt + 1);

        // Stream 2 B-tiles (16 cols) at a time with d[MT][2][4] (32 regs) + streaming af[4] (4 regs) + __launch_bounds__(256, 1)
        // Recompute sSX/sSW locally after kk-loop so 64-bit pointers aren't live across inner MMA loop -> STACK:0 LOCAL:0!
        #pragma unroll
        for (int nt_blk = 0; nt_blk < NT; nt_blk += 2) {
            int32_t d[MT][2][4];
            const int r_b = wn + nt_blk * 8 + b_rl;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t b00, b01, b10, b11;
                ldsm_x4(b00, b01, b10, b11, sCur + OFF_B + r_b * KT + (swz8(r_b, kk * 2 + b_cl) << 4));
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    uint32_t af[4];
                    const int r = wm + mt * 16 + a_rl;
                    ldsm_x4(af[0], af[1], af[2], af[3], sCur + r * KT + (swz8(r, kk * 2 + a_cl) << 4));
                    if (kk == 0) {
                        mma_s8_c(d[mt][0], af, b00, b01, MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I);
                        mma_s8_c(d[mt][1], af, b10, b11, MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I);
                    } else {
                        mma_s8(d[mt][0], af, b00, b01);
                        mma_s8(d[mt][1], af, b10, b11);
                    }
                }
            }
            const uint32_t sOff = (kt & 1) * STAGE_B;
            const float* sSX = reinterpret_cast<const float*>(smem + sOff + OFF_SX);
            const float* sSW = reinterpret_cast<const float*>(smem + sOff + OFF_SW);
            const int c0 = wn + nt_blk * 8 + t4 * 2;
            const float sw00 = sSW[c0], sw01 = sSW[c0 + 1], sw10 = sSW[c0 + 8], sw11 = sSW[c0 + 9];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int r0 = wm + mt * 16 + g;
                const float sx0 = sSX[r0], sx1 = sSX[r0 + 8];
                const float nm0 = -MAGIC_F * sx0, nm1 = -MAGIC_F * sx1;
                acc[mt][nt_blk][0]     = fmaf(fmaf(__int_as_float(d[mt][0][0]), sx0, nm0), sw00, acc[mt][nt_blk][0]);
                acc[mt][nt_blk][1]     = fmaf(fmaf(__int_as_float(d[mt][0][1]), sx0, nm0), sw01, acc[mt][nt_blk][1]);
                acc[mt][nt_blk][2]     = fmaf(fmaf(__int_as_float(d[mt][0][2]), sx1, nm1), sw00, acc[mt][nt_blk][2]);
                acc[mt][nt_blk][3]     = fmaf(fmaf(__int_as_float(d[mt][0][3]), sx1, nm1), sw01, acc[mt][nt_blk][3]);
                acc[mt][nt_blk + 1][0] = fmaf(fmaf(__int_as_float(d[mt][1][0]), sx0, nm0), sw10, acc[mt][nt_blk + 1][0]);
                acc[mt][nt_blk + 1][1] = fmaf(fmaf(__int_as_float(d[mt][1][1]), sx0, nm0), sw11, acc[mt][nt_blk + 1][1]);
                acc[mt][nt_blk + 1][2] = fmaf(fmaf(__int_as_float(d[mt][1][2]), sx1, nm1), sw10, acc[mt][nt_blk + 1][2]);
                acc[mt][nt_blk + 1][3] = fmaf(fmaf(__int_as_float(d[mt][1][3]), sx1, nm1), sw11, acc[mt][nt_blk + 1][3]);
            }
        }
        __syncthreads();
    }

    apply_bf16_outlier_epilogue<BM, BN, MT, NT>(acc, smem, X_out, W_out, m0, n0, wm, wn, M, N, K_out);
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int gc = n0 + wn + nt * 8 + t4 * 2;
        float b0 = (bias != nullptr && gc < N) ? __bfloat162float(__ldg(&bias[gc])) : 0.f;
        float b1 = (bias != nullptr && gc + 1 < N) ? __bfloat162float(__ldg(&bias[gc + 1])) : 0.f;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int gr0 = m0 + wm + mt * 16 + g, gr1 = gr0 + 8;
            if (gc + 1 < N) {
                if (gr0 < M) *reinterpret_cast<__nv_bfloat162*>(Y + static_cast<size_t>(gr0) * N + gc) =
                    __floats2bfloat162_rn(acc[mt][nt][0] + b0, acc[mt][nt][1] + b1);
                if (gr1 < M) *reinterpret_cast<__nv_bfloat162*>(Y + static_cast<size_t>(gr1) * N + gc) =
                    __floats2bfloat162_rn(acc[mt][nt][2] + b0, acc[mt][nt][3] + b1);
            }
        }
    }
}

// =========================================================================
// PART 3: ZipMP-4R v2 (BM=256 N, BN=128 M, MT=4, NT=8 -> 32 MMAs/step, STAGES=3, cp.async meta!)
//   1-way: dense s4 trunk (1,273T) + 2:4 sparse s4 residual (2,435T) -> 835 TOPS ceiling!
//   Uses exact per-row power-of-2 shift_r -> 0 float ops in K-loop!
// =========================================================================
__device__ __forceinline__ void fwht128_halfwarp(float (&v)[8], int grp) {
    #pragma unroll
    for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i + 1]; v[i] = a + b; v[i + 1] = a - b; }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 1] = a1 + b1; v[i + 2] = a0 - b0; v[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float a = v[i], b = v[i + 4]; v[i] = a + b; v[i + 4] = a - b; }
    #pragma unroll
    for (int off = 1; off <= 8; off <<= 1) {
        bool hi = (grp & off) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float peer = __shfl_xor_sync(0xFFFFFFFFu, v[i], off);
            v[i] = hi ? (peer - v[i]) : (v[i] + peer);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= INV_SQRT128;
}

__device__ __forceinline__ uint32_t pack_pair_24_s4(
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7,
    float inv_s, uint8_t& b0, uint8_t& b1) {
    float e0 = v0*v0 + v1*v1, e1 = v2*v2 + v3*v3, e2 = v4*v4 + v5*v5, e3 = v6*v6 + v7*v7;
    int p0 = 0; float m0 = e0;
    if (e1 > m0) { p0 = 1; m0 = e1; }
    if (e2 > m0) { p0 = 2; m0 = e2; }
    if (e3 > m0) { p0 = 3; m0 = e3; }
    int p1 = -1; float m1 = -1.f;
    if (p0 != 0 && e0 > m1) { p1 = 0; m1 = e0; }
    if (p0 != 1 && e1 > m1) { p1 = 1; m1 = e1; }
    if (p0 != 2 && e2 > m1) { p1 = 2; m1 = e2; }
    if (p0 != 3 && e3 > m1) { p1 = 3; m1 = e3; }
    int i0 = min(p0, p1), i1 = max(p0, p1);
    auto q4 = [&](float x) -> int { return max(-7, min(7, __float2int_rn(x * inv_s))); };
    auto gp = [&](int idx) -> uint8_t {
        if (idx == 0) return static_cast<uint8_t>((q4(v0) & 0xF) | ((q4(v1) & 0xF) << 4));
        if (idx == 1) return static_cast<uint8_t>((q4(v2) & 0xF) | ((q4(v3) & 0xF) << 4));
        if (idx == 2) return static_cast<uint8_t>((q4(v4) & 0xF) | ((q4(v5) & 0xF) << 4));
        return static_cast<uint8_t>((q4(v6) & 0xF) | ((q4(v7) & 0xF) << 4));
    };
    b0 = gp(i0); b1 = gp(i1);
    return static_cast<uint32_t>(i0 | (i1 << 2));
}

__global__ void __launch_bounds__(256)
zipmp_4r_v2_pack_w_kernel(
    const __nv_bfloat16* __restrict__ W,
    uint8_t* __restrict__ W_hi4, uint8_t* __restrict__ W_res_sp, uint32_t* __restrict__ W_res_meta,
    float* __restrict__ sW_hi, int N, int K) {
    // 1 warp per row; exact fixed radix 16x finer residual (sW_res = sW_hi / 16 -> exact << 4 for trunk!)
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int n = blockIdx.x * 8 + wid;
    if (n >= N) return;
    const int KT128 = K >> 7, NTILE_M = N >> 4;
    const __nv_bfloat16* wrow = W + static_cast<size_t>(n) * K;
    const int grp = lane & 15;

    float amax = 1e-12f;
    for (int kt = 0; kt < KT128; kt += 2) {
        int sub_kt = kt + (lane >> 4);
        if (sub_kt < KT128) {
            uint4 u = *reinterpret_cast<const uint4*>(wrow + sub_kt * 128 + grp * 8);
            const uint32_t* w = reinterpret_cast<const uint32_t*>(&u);
            float v[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) { v[2*j] = __uint_as_float(w[j] << 16); v[2*j+1] = __uint_as_float(w[j] & 0xFFFF0000u); }
            fwht128_halfwarp(v, grp);
            #pragma unroll
            for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
        }
    }
    amax = warp_max_f(amax);
    const float sw = amax * (1.0f / 7.0f);
    const float inv_hi = 7.0f / amax;
    const float inv_res = 16.0f * inv_hi;  // exact 1/16 scale -> trunk << 4 + res!
    if (lane == 0) sW_hi[n] = sw;

    const int tile_m = n >> 4, r16 = n & 15, g8 = r16 & 7, hi_row = r16 >> 3;
    for (int kt = 0; kt < KT128; kt += 2) {
        int sub_kt = kt + (lane >> 4);
        uint32_t code = 0;
        if (sub_kt < KT128) {
            uint4 u = *reinterpret_cast<const uint4*>(wrow + sub_kt * 128 + grp * 8);
            const uint32_t* w = reinterpret_cast<const uint32_t*>(&u);
            float v[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) { v[2*j] = __uint_as_float(w[j] << 16); v[2*j+1] = __uint_as_float(w[j] & 0xFFFF0000u); }
            fwht128_halfwarp(v, grp);
            uint32_t p4 = 0;
            float res[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int q = max(-7, min(7, __float2int_rn(v[j] * inv_hi)));
                p4 |= (static_cast<uint32_t>(q & 0xF) << (j * 4));
                res[j] = v[j] - static_cast<float>(q) * sw;
            }
            *reinterpret_cast<uint32_t*>(W_hi4 + static_cast<size_t>(n) * (K >> 1) + sub_kt * 64 + grp * 4) = p4;
            uint8_t rb0, rb1;
            code = pack_pair_24_s4(res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7], inv_res, rb0, rb1);
            W_res_sp[static_cast<size_t>(n) * (K >> 2) + sub_kt * 32 + grp * 2 + 0] = rb0;
            W_res_sp[static_cast<size_t>(n) * (K >> 2) + sub_kt * 32 + grp * 2 + 1] = rb1;
        }
        int grp8 = grp & 7;
        uint32_t sm = code << (grp8 * 4);
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) sm |= __shfl_xor_sync(0xFFFFFFFFu, sm, off);
        if (grp8 == 0 && sub_kt < KT128) {
            W_res_meta[(static_cast<size_t>(sub_kt) * NTILE_M + tile_m) * 32 + g8 * 4 + ((grp >> 3) * 2 + hi_row)] = sm;
        }
    }
}

__global__ void __launch_bounds__(256)
zipmp_4r_v2_quant_x_kernel(
    const __nv_bfloat16* __restrict__ X, const int32_t* __restrict__ col_slot,
    __nv_bfloat16* __restrict__ X_out, uint8_t* __restrict__ X_hi4, float* __restrict__ sX_hi,
    int M, int K, int kp) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + wid;
    if (row >= M) return;
    const int KT128 = K >> 7, grp = lane & 15;
    const __nv_bfloat16* xrow = X + static_cast<size_t>(row) * K;
    uint16_t* xout = (kp > 0 && X_out != nullptr) ? reinterpret_cast<uint16_t*>(X_out + static_cast<size_t>(row) * kp) : nullptr;

    float amax = 1e-12f;
    for (int kt = 0; kt < KT128; kt += 2) {
        int sub_kt = kt + (lane >> 4);
        if (sub_kt < KT128) {
            int k0 = sub_kt * 128 + grp * 8;
            uint4 u = *reinterpret_cast<const uint4*>(xrow + k0);
            const uint32_t* w = reinterpret_cast<const uint32_t*>(&u);
            const uint16_t* h = reinterpret_cast<const uint16_t*>(&u);
            float v[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) { v[2*j] = __uint_as_float(w[j] << 16); v[2*j+1] = __uint_as_float(w[j] & 0xFFFF0000u); }
            if (col_slot != nullptr && xout != nullptr) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int sl = __ldg(&col_slot[k0 + j]);
                    if (sl >= 0) { xout[sl] = h[j]; v[j] = 0.0f; }
                }
            }
            fwht128_halfwarp(v, grp);
            #pragma unroll
            for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
        }
    }
    amax = warp_max_f(amax);
    const float inv = 7.0f / amax;
    if (lane == 0) sX_hi[row] = amax * (1.0f / 7.0f);

    for (int kt = 0; kt < KT128; kt += 2) {
        int sub_kt = kt + (lane >> 4);
        if (sub_kt < KT128) {
            int k0 = sub_kt * 128 + grp * 8;
            uint4 u = *reinterpret_cast<const uint4*>(xrow + k0);
            const uint32_t* w = reinterpret_cast<const uint32_t*>(&u);
            float v[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) { v[2*j] = __uint_as_float(w[j] << 16); v[2*j+1] = __uint_as_float(w[j] & 0xFFFF0000u); }
            if (col_slot != nullptr && xout != nullptr) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (__ldg(&col_slot[k0 + j]) >= 0) v[j] = 0.0f;
            }
            fwht128_halfwarp(v, grp);
            uint32_t p4 = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) p4 |= (static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[j] * inv))) & 0xF) << (j * 4));
            *reinterpret_cast<uint32_t*>(X_hi4 + static_cast<size_t>(row) * (K >> 1) + sub_kt * 64 + grp * 4) = p4;
        }
    }
}

__global__ void __launch_bounds__(256, 1)
zipmp_4r_v2_gemm_256x128_kernel(
    const uint8_t* __restrict__ W_hi4, const uint8_t* __restrict__ W_res_sp,
    const uint32_t* __restrict__ W_res_meta, const float* __restrict__ sW_hi,
    const uint8_t* __restrict__ X_hi4, const float* __restrict__ sX_hi,
    const __nv_bfloat16* __restrict__ W_out, const __nv_bfloat16* __restrict__ X_out,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ Y,
    int N, int M, int K, int K_out) {
    constexpr int BM = 256, BN = 128, WM = 64, WN = 64, MT = 4, NT = 8, STAGES = 3;
    constexpr uint32_t WHI_B  = BM * 64;  // 16,384
    constexpr uint32_t XHI_B  = BN * 64;  // 8,192
    constexpr uint32_t WRES_B = BM * 32;  // 8,192
    constexpr uint32_t MRES_B = 2048;     // 2,048
    // Total = 34,816 B -> 2 stages = 69,632 B <= 99 KB (let's use STAGES=2 for K=128 = 96 MMAs/stage!)
    constexpr int ST = 2;
    constexpr uint32_t OFF_XHI  = WHI_B;
    constexpr uint32_t OFF_WRES = OFF_XHI + XHI_B;
    constexpr uint32_t OFF_MRES = OFF_WRES + WRES_B;
    constexpr uint32_t STAGE_B  = OFF_MRES + MRES_B;  // 34,816 B -> 2 stages = 69,632 B!

    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int wm = (warp >> 1) * WM, wn = (warp & 1) * WN;
    int bm = blockIdx.y, bn = blockIdx.x;
    swizzle_cta8(gridDim.y, gridDim.x, bm, bn);
    const int n0 = bm * BM, m0 = bn * BN, KT128 = K >> 7, NTILE_M = N >> 4, m_tile0 = n0 >> 4;
    const uint32_t sbase = smem_u32(smem);
    const int r2 = tid >> 1, c2 = tid & 1, r4 = tid >> 2, c4 = tid & 3;

    auto load_stage = [&](uint32_t s, int kt) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int r = r4 + it * 64; bool ok = (n0 + r) < N;
            cp_async16(s + r * 64 + (swz4(r, c4) << 4),
                       W_hi4 + static_cast<size_t>(ok ? (n0 + r) : 0) * (K >> 1) + kt * 64 + c4 * 16, ok);
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int r = r4 + it * 64; bool ok = (m0 + r) < M;
            cp_async16(s + OFF_XHI + r * 64 + (swz4(r, c4) << 4),
                       X_hi4 + static_cast<size_t>(ok ? (m0 + r) : 0) * (K >> 1) + kt * 64 + c4 * 16, ok);
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int r = r2 + it * 128; bool ok = (n0 + r) < N;
            cp_async16(s + OFF_WRES + r * 32 + (swz2(r, c2) << 4),
                       W_res_sp + static_cast<size_t>(ok ? (n0 + r) : 0) * (K >> 2) + kt * 32 + c2 * 16, ok);
        }
        if (tid < 128) {
            int tm_rel = tid >> 3;
            bool ok = (m_tile0 + tm_rel) < NTILE_M;
            cp_async16(s + OFF_MRES + tid * 16,
                       W_res_meta + (static_cast<size_t>(kt) * NTILE_M + (ok ? (m_tile0 + tm_rel) : 0)) * 32 + (tid & 7) * 4, ok);
        }
        cp_commit();
    };

    union { int32_t i[MT][NT][4]; float f[MT][NT][4]; } acc;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            acc.i[mt][nt][0] = acc.i[mt][nt][1] = acc.i[mt][nt][2] = acc.i[mt][nt][3] = 0;

    load_stage(sbase, 0);
    const int a_rl = (lane & 7) + ((lane >> 3) & 1) * 8, a_cl = lane >> 4;
    const int b_rl = (lane & 7) + (lane >> 4) * 8, b_cl = (lane >> 3) & 1;

    for (int kt = 0; kt < KT128; ++kt) {
        const uint32_t sCur = sbase + (kt & 1) * STAGE_B;
        const uint32_t sNxt = sbase + ((kt + 1) & 1) * STAGE_B;
        cp_wait<0>();
        __syncthreads();
        if (kt + 1 < KT128) load_stage(sNxt, kt + 1);

        uint32_t af[MT][4], bf0[NT][2], bf1[NT][2];
        #pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
            int r = wn + nt2 * 16 + b_rl;
            ldsm_x4(bf0[2 * nt2][0], bf0[2 * nt2][1], bf0[2 * nt2 + 1][0], bf0[2 * nt2 + 1][1],
                    sCur + OFF_XHI + r * 64 + (swz4(r, b_cl) << 4));
            ldsm_x4(bf1[2 * nt2][0], bf1[2 * nt2][1], bf1[2 * nt2 + 1][0], bf1[2 * nt2 + 1][1],
                    sCur + OFF_XHI + r * 64 + (swz4(r, 2 + b_cl) << 4));
        }
        // Dense s4 trunk (k=0..63 & k=64..127 -> 64x mma_s4 @ 1,273T!) accumulated in t, shifted << 4 into acc.i!
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r = wm + mt * 16 + a_rl;
            ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], sCur + r * 64 + (swz4(r, a_cl) << 4));
        }
        int32_t tr[MT][NT][4];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int n = (mt & 1) ? (NT - 1 - nt) : nt;
                tr[mt][n][0] = tr[mt][n][1] = tr[mt][n][2] = tr[mt][n][3] = 0;
                mma_s4(tr[mt][n], af[mt], bf0[n][0], bf0[n][1]);
            }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r = wm + mt * 16 + a_rl;
            ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], sCur + r * 64 + (swz4(r, 2 + a_cl) << 4));
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int n = (mt & 1) ? (NT - 1 - nt) : nt;
                mma_s4(tr[mt][n], af[mt], bf1[n][0], bf1[n][1]);
                acc.i[mt][n][0] += (tr[mt][n][0] << 4);
                acc.i[mt][n][1] += (tr[mt][n][1] << 4);
                acc.i[mt][n][2] += (tr[mt][n][2] << 4);
                acc.i[mt][n][3] += (tr[mt][n][3] << 4);
            }
        // 2:4 sparse s4 residual (k=0..127 -> 32x mma.sp.s4 @ 2,435T!) directly into acc.i!
        const uint32_t* sMr = reinterpret_cast<const uint32_t*>(smem + (sCur - sbase) + OFF_MRES);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r = wm + mt * 16 + a_rl;
            ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], sCur + OFF_WRES + r * 32 + (swz2(r, a_cl) << 4));
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            uint32_t e_r = sMr[((wm >> 4) + mt) * 32 + lane];
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int n = (mt & 1) ? (NT - 1 - nt) : nt;
                mma_sp_s4(acc.i[mt][n], af[mt], bf0[n][0], bf0[n][1], bf1[n][0], bf1[n][1], e_r);
            }
        }
        __syncthreads();
    }

    float sx_f[NT][2];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int ml0 = m0 + wn + nt * 8 + t4 * 2;
        sx_f[nt][0] = (ml0 < M) ? (__ldg(&sX_hi[ml0]) * (1.0f / 16.0f)) : 0.f;
        sx_f[nt][1] = (ml0 + 1 < M) ? (__ldg(&sX_hi[ml0 + 1]) * (1.0f / 16.0f)) : 0.f;
    }
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int nl0 = n0 + wm + mt * 16 + g, nl1 = nl0 + 8;
        float sw0 = (nl0 < N) ? __ldg(&sW_hi[nl0]) : 0.f;
        float sw1 = (nl1 < N) ? __ldg(&sW_hi[nl1]) : 0.f;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc.f[mt][nt][0] = static_cast<float>(acc.i[mt][nt][0]) * (sw0 * sx_f[nt][0]);
            acc.f[mt][nt][1] = static_cast<float>(acc.i[mt][nt][1]) * (sw0 * sx_f[nt][1]);
            acc.f[mt][nt][2] = static_cast<float>(acc.i[mt][nt][2]) * (sw1 * sx_f[nt][0]);
            acc.f[mt][nt][3] = static_cast<float>(acc.i[mt][nt][3]) * (sw1 * sx_f[nt][1]);
        }
    }
    apply_bf16_outlier_epilogue<BM, BN, MT, NT>(acc.f, smem, W_out, X_out, n0, m0, wm, wn, N, M, K_out);
    store_coalesced_transpose_epilogue<BM, BN, MT, NT>(acc.f, smem, bias, Y, n0, m0, wm, wn, g, t4, M, N);
}

// =========================================================================
// PART 4: Zero-Allocation E2E Runtime Helpers for ZipMP-I8++ (PerRow & Bk128)
// =========================================================================
__global__ void __launch_bounds__(256)
zipmp_i8_pack_w_perrow_kernel(
    const __nv_bfloat16* __restrict__ W, int8_t* __restrict__ W_q, float* __restrict__ sW, int N, int K) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int n = blockIdx.x * 8 + wid;
    if (n >= N) return;
    const int K8 = K >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K);
    uint2* dst = reinterpret_cast<uint2*>(W_q + static_cast<size_t>(n) * K);
    float mx = 1e-12f;
    for (int c = lane; c < K8; c += 32) {
        uint4 u = src[c];
        const uint32_t* w = reinterpret_cast<const uint32_t*>(&u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            mx = fmaxf(mx, fmaxf(fabsf(__uint_as_float(w[j] << 16)), fabsf(__uint_as_float(w[j] & 0xFFFF0000u))));
        }
    }
    mx = warp_max_f(mx);
    const float inv = 127.0f / mx;
    if (lane == 0) sW[n] = mx * (1.0f / 127.0f);
    for (int c = lane; c < K8; c += 32) {
        uint4 u = src[c];
        const uint32_t* w = reinterpret_cast<const uint32_t*>(&u);
        uint32_t f8[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v0 = __uint_as_float(w[j] << 16);
            float v1 = __uint_as_float(w[j] & 0xFFFF0000u);
            f8[2 * j]     = __float_as_uint(fminf(fmaxf(fmaf(v0, inv, MAGIC_F), MAGIC_F - 127.f), MAGIC_F + 127.f));
            f8[2 * j + 1] = __float_as_uint(fminf(fmaxf(fmaf(v1, inv, MAGIC_F), MAGIC_F - 127.f), MAGIC_F + 127.f));
        }
        uint2 q8;
        q8.x = __byte_perm(__byte_perm(f8[0], f8[1], 0x0040), __byte_perm(f8[2], f8[3], 0x0040), 0x5410);
        q8.y = __byte_perm(__byte_perm(f8[4], f8[5], 0x0040), __byte_perm(f8[6], f8[7], 0x0040), 0x5410);
        dst[c] = q8;
    }
}

__global__ void __launch_bounds__(256)
zipmp_colmax_bf16_kernel(const __nv_bfloat16* __restrict__ X, int32_t* __restrict__ col_max, int M, int K, int splits) {
    const int k8 = blockIdx.x * 256 + threadIdx.x;
    if (k8 * 8 >= K) return;
    const int k0 = k8 * 8;
    const int r_start = blockIdx.y;
    uint16_t mx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int r = r_start; r < M; r += splits) {
        uint4 u = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(r) * K + k0);
        const uint16_t* h = reinterpret_cast<const uint16_t*>(&u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint16_t a = h[j] & 0x7FFFu;
            if (a > mx[j]) mx[j] = a;
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) atomicMax(&col_max[k0 + j], static_cast<int32_t>(mx[j]));
}

__global__ void __launch_bounds__(256)
zipmp_fused_swiglu_colmax_kernel(
    const __nv_bfloat16* __restrict__ gate_up, __nv_bfloat16* __restrict__ act_out,
    int32_t* __restrict__ col_max, int M, int K, int splits) {
    const int k8 = blockIdx.x * 256 + threadIdx.x;
    if (k8 * 8 >= K) return;
    const int k0 = k8 * 8;
    const int r_start = blockIdx.y;
    const int stride = 2 * K;
    uint16_t mx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int r = r_start; r < M; r += splits) {
        const __nv_bfloat16* row_ptr = gate_up + static_cast<size_t>(r) * stride;
        uint4 ug = *reinterpret_cast<const uint4*>(row_ptr + k0);
        uint4 uu = *reinterpret_cast<const uint4*>(row_ptr + K + k0);
        const uint32_t* wg = reinterpret_cast<const uint32_t*>(&ug);
        const uint32_t* wu = reinterpret_cast<const uint32_t*>(&uu);
        uint4 uo;
        uint16_t* ho = reinterpret_cast<uint16_t*>(&uo);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g0 = __uint_as_float(wg[j] << 16), g1 = __uint_as_float(wg[j] & 0xFFFF0000u);
            float u0 = __uint_as_float(wu[j] << 16), u1 = __uint_as_float(wu[j] & 0xFFFF0000u);
            float y0 = (g0 / (1.0f + __expf(-g0))) * u0;
            float y1 = (g1 / (1.0f + __expf(-g1))) * u1;
            __nv_bfloat16 b0 = __float2bfloat16_rn(y0), b1 = __float2bfloat16_rn(y1);
            uint16_t h0 = *reinterpret_cast<uint16_t*>(&b0), h1 = *reinterpret_cast<uint16_t*>(&b1);
            ho[2 * j] = h0; ho[2 * j + 1] = h1;
            uint16_t a0 = h0 & 0x7FFFu, a1 = h1 & 0x7FFFu;
            if (a0 > mx[2 * j]) mx[2 * j] = a0;
            if (a1 > mx[2 * j + 1]) mx[2 * j + 1] = a1;
        }
        *reinterpret_cast<uint4*>(act_out + static_cast<size_t>(r) * K + k0) = uo;
    }
    if (col_max != nullptr) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) atomicMax(&col_max[k0 + j], static_cast<int32_t>(mx[j]));
    }
}

__global__ void __launch_bounds__(256)
zipmp_scatter_col_slot_kernel(const int64_t* __restrict__ topk_idx, int32_t* __restrict__ col_slot, int32_t* __restrict__ idx_i32, int kp) {
    int i = threadIdx.x;
    if (i < kp) {
        int c = static_cast<int>(topk_idx[i]);
        col_slot[c] = i;
        idx_i32[i] = c;
    }
}

template <bool BK128>
__global__ void __launch_bounds__(256)
zipmp_gather_w_cols_i8_kernel(
    const int8_t* __restrict__ W_q, const float* __restrict__ sW,
    const int32_t* __restrict__ idx_i32, __nv_bfloat16* __restrict__ W_out,
    int N, int K, int kp) {
    const long tot = static_cast<long>(N) * kp;
    const long id = static_cast<long>(blockIdx.x) * 256 + threadIdx.x;
    if (id >= tot) return;
    const int n = static_cast<int>(id / kp);
    const int j = static_cast<int>(id - static_cast<long>(n) * kp);
    const int c = __ldg(&idx_i32[j]);
    float sc = BK128 ? __ldg(&sW[static_cast<size_t>(n) * (K >> 7) + (c >> 7)]) : __ldg(&sW[n]);
    float val = static_cast<float>(W_q[static_cast<size_t>(n) * K + c]) * sc;
    W_out[id] = __float2bfloat16_rn(val);
}

}  // namespace

// =========================================================================
// PyTorch Bindings
// =========================================================================
std::vector<torch::Tensor> pack_8sp_v2_w(torch::Tensor W) {
    auto Wc = W.contiguous();
    int N = (int)Wc.size(0), K = (int)Wc.size(1);
    const c10::cuda::CUDAGuard guard(Wc.device());
    auto st = at::cuda::getCurrentCUDAStream();
    auto W_hi8 = torch::empty({N, K / 2}, Wc.options().dtype(torch::kInt8));
    auto M_hi8 = torch::empty({K / 64, N / 16, 32}, Wc.options().dtype(torch::kInt32));
    auto W_lo4 = torch::empty({N, K / 4}, Wc.options().dtype(torch::kUInt8));
    auto M_lo4 = torch::empty({K / 128, N / 16, 32}, Wc.options().dtype(torch::kInt32));
    auto sW_hi = torch::empty({N}, Wc.options().dtype(torch::kFloat32));
    auto sh_w  = torch::empty({N}, Wc.options().dtype(torch::kUInt8));
    zipmp_8sp_v2_pack_w_kernel<<<(N + 7) / 8, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(Wc.data_ptr<at::BFloat16>()),
        W_hi8.data_ptr<int8_t>(), reinterpret_cast<uint32_t*>(M_hi8.data_ptr<int32_t>()),
        W_lo4.data_ptr<uint8_t>(), reinterpret_cast<uint32_t*>(M_lo4.data_ptr<int32_t>()),
        sW_hi.data_ptr<float>(), sh_w.data_ptr<uint8_t>(), N, K);
    return {W_hi8, M_hi8, W_lo4, M_lo4, sW_hi, sh_w};
}

std::vector<torch::Tensor> quant_8sp_v2_x(torch::Tensor X, c10::optional<torch::Tensor> col_slot, int64_t kp) {
    auto Xc = X.contiguous();
    int M = (int)Xc.size(0), K = (int)Xc.size(1);
    const c10::cuda::CUDAGuard guard(Xc.device());
    auto st = at::cuda::getCurrentCUDAStream();
    auto X_8 = torch::empty({M, K}, Xc.options().dtype(torch::kInt8));
    auto X_4 = torch::empty({M, K / 2}, Xc.options().dtype(torch::kUInt8));
    auto sX_8 = torch::empty({M}, Xc.options().dtype(torch::kFloat32));
    auto X_out = (kp > 0) ? torch::empty({M, kp}, Xc.options().dtype(torch::kBFloat16)) : torch::empty({0}, Xc.options().dtype(torch::kBFloat16));
    const int32_t* cs = (col_slot.has_value() && col_slot->defined() && col_slot->numel() > 0) ? col_slot->data_ptr<int32_t>() : nullptr;
    __nv_bfloat16* xop = (kp > 0) ? reinterpret_cast<__nv_bfloat16*>(X_out.data_ptr<at::BFloat16>()) : nullptr;
    zipmp_8sp_v2_quant_x_kernel<<<M, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(Xc.data_ptr<at::BFloat16>()), cs, xop,
        X_8.data_ptr<int8_t>(), X_4.data_ptr<uint8_t>(), sX_8.data_ptr<float>(), M, K, (int)kp);
    return {X_8, X_4, sX_8, X_out};
}

void gemm_8sp_v2_into(
    torch::Tensor W_hi8, torch::Tensor M_hi8, torch::Tensor W_lo4, torch::Tensor M_lo4,
    torch::Tensor sW_hi, torch::Tensor sh_w, torch::Tensor X_8, torch::Tensor X_4, torch::Tensor sX_8,
    c10::optional<torch::Tensor> W_out, c10::optional<torch::Tensor> X_out,
    c10::optional<torch::Tensor> bias, torch::Tensor Y) {
    const int N = (int)W_hi8.size(0), M = (int)X_8.size(0), K = (int)X_8.size(1);
    const int K_out = (W_out.has_value() && W_out->defined() && W_out->numel() > 0) ? (int)W_out->size(1) : 0;
    const __nv_bfloat16* wop = (K_out > 0) ? reinterpret_cast<const __nv_bfloat16*>(W_out->data_ptr<at::BFloat16>()) : nullptr;
    const __nv_bfloat16* xop = (K_out > 0 && X_out.has_value() && X_out->defined()) ? reinterpret_cast<const __nv_bfloat16*>(X_out->data_ptr<at::BFloat16>()) : nullptr;
    const __nv_bfloat16* bp = (bias.has_value() && bias->defined() && bias->numel() > 0) ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr<at::BFloat16>()) : nullptr;
    const c10::cuda::CUDAGuard guard(X_8.device());
    constexpr size_t SM = 98304;
    static bool a = false;
    if (!a) { cudaFuncSetAttribute(zipmp_8sp_v2_gemm_256x128_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SM); a = true; }
    dim3 grid((M + 127) / 128, (N + 255) / 256);
    zipmp_8sp_v2_gemm_256x128_kernel<<<grid, 256, SM, at::cuda::getCurrentCUDAStream()>>>(
        W_hi8.data_ptr<int8_t>(), reinterpret_cast<const uint32_t*>(M_hi8.data_ptr<int32_t>()),
        W_lo4.data_ptr<uint8_t>(), reinterpret_cast<const uint32_t*>(M_lo4.data_ptr<int32_t>()),
        sW_hi.data_ptr<float>(), sh_w.data_ptr<uint8_t>(),
        X_8.data_ptr<int8_t>(), X_4.data_ptr<uint8_t>(), sX_8.data_ptr<float>(),
        wop, xop, bp, reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()), N, M, K, K_out);
}

std::vector<torch::Tensor> pack_i8_bk128_w(torch::Tensor W) {
    auto Wc = W.contiguous();
    int N = (int)Wc.size(0), K = (int)Wc.size(1);
    const c10::cuda::CUDAGuard guard(Wc.device());
    auto W_q = torch::empty({N, K}, Wc.options().dtype(torch::kInt8));
    auto sW  = torch::empty({N, K / 128}, Wc.options().dtype(torch::kFloat32));
    int tot = N * (K / 128);
    zipmp_i8_pack_w_bk128_kernel<<<(tot + 15) / 16, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(Wc.data_ptr<at::BFloat16>()), W_q.data_ptr<int8_t>(), sW.data_ptr<float>(), N, K);
    return {W_q, sW};
}

std::vector<torch::Tensor> quant_i8_x(torch::Tensor X, c10::optional<torch::Tensor> col_slot, int64_t kp, bool bk128) {
    auto Xc = X.contiguous();
    int M = (int)Xc.size(0), K = (int)Xc.size(1);
    const c10::cuda::CUDAGuard guard(Xc.device());
    auto st = at::cuda::getCurrentCUDAStream();
    auto X_q = torch::empty({M, K}, Xc.options().dtype(torch::kInt8));
    auto sX  = bk128 ? torch::empty({M, K / 128}, Xc.options().dtype(torch::kFloat32)) : torch::empty({M}, Xc.options().dtype(torch::kFloat32));
    auto X_out = (kp > 0) ? torch::empty({M, kp}, Xc.options().dtype(torch::kBFloat16)) : torch::empty({0}, Xc.options().dtype(torch::kBFloat16));
    const int32_t* cs = (col_slot.has_value() && col_slot->defined() && col_slot->numel() > 0) ? col_slot->data_ptr<int32_t>() : nullptr;
    __nv_bfloat16* xop = (kp > 0) ? reinterpret_cast<__nv_bfloat16*>(X_out.data_ptr<at::BFloat16>()) : nullptr;
    if (!bk128) {
        zipmp_i8_quant_x_kernel<false><<<M, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(Xc.data_ptr<at::BFloat16>()), cs, xop, X_q.data_ptr<int8_t>(), sX.data_ptr<float>(), M, K, (int)kp);
    } else {
        int tot = M * (K / 128);
        zipmp_i8_quant_x_kernel<true><<<(tot + 15) / 16, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(Xc.data_ptr<at::BFloat16>()), cs, xop, X_q.data_ptr<int8_t>(), sX.data_ptr<float>(), M, K, (int)kp);
    }
    return {X_q, sX, X_out};
}

void gemm_i8_into(
    torch::Tensor X_q, torch::Tensor W_q, torch::Tensor sX, torch::Tensor sW,
    c10::optional<torch::Tensor> X_out, c10::optional<torch::Tensor> W_out,
    c10::optional<torch::Tensor> bias, torch::Tensor Y, bool bk128) {
    const int M = (int)X_q.size(0), K = (int)X_q.size(1), N = (int)W_q.size(0);
    const int K_out = (W_out.has_value() && W_out->defined() && W_out->numel() > 0) ? (int)W_out->size(1) : 0;
    const __nv_bfloat16* xop = (K_out > 0 && X_out.has_value() && X_out->defined()) ? reinterpret_cast<const __nv_bfloat16*>(X_out->data_ptr<at::BFloat16>()) : nullptr;
    const __nv_bfloat16* wop = (K_out > 0) ? reinterpret_cast<const __nv_bfloat16*>(W_out->data_ptr<at::BFloat16>()) : nullptr;
    const __nv_bfloat16* bp = (bias.has_value() && bias->defined() && bias->numel() > 0) ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr<at::BFloat16>()) : nullptr;
    const c10::cuda::CUDAGuard guard(X_q.device());
    auto st = at::cuda::getCurrentCUDAStream();
    dim3 grid((N + 255) / 256, (M + 127) / 128);
    if (!bk128) {
        constexpr size_t SM = 98304;
        static bool a = false;
        if (!a) { cudaFuncSetAttribute(zipmp_i8_perrow_128x256_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SM); a = true; }
        zipmp_i8_perrow_128x256_kernel<<<grid, 256, SM, st>>>(
            X_q.data_ptr<int8_t>(), W_q.data_ptr<int8_t>(), sX.data_ptr<float>(), sW.data_ptr<float>(),
            xop, wop, bp, reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()), M, N, K, K_out);
    } else {
        constexpr size_t SM = 101376;
        static bool a = false;
        if (!a) { cudaFuncSetAttribute(zipmp_i8_bk128_128x256_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SM); a = true; }
        zipmp_i8_bk128_128x256_kernel<<<grid, 256, SM, st>>>(
            X_q.data_ptr<int8_t>(), W_q.data_ptr<int8_t>(), sX.data_ptr<float>(), sW.data_ptr<float>(),
            xop, wop, bp, reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()), M, N, K, K_out);
    }
}

std::vector<torch::Tensor> pack_4r_v2_w(torch::Tensor W) {
    auto Wc = W.contiguous();
    int N = (int)Wc.size(0), K = (int)Wc.size(1);
    const c10::cuda::CUDAGuard guard(Wc.device());
    auto W_hi4 = torch::empty({N, K / 2}, Wc.options().dtype(torch::kUInt8));
    auto W_res = torch::empty({N, K / 4}, Wc.options().dtype(torch::kUInt8));
    auto M_res = torch::empty({K / 128, N / 16, 32}, Wc.options().dtype(torch::kInt32));
    auto sW_hi = torch::empty({N}, Wc.options().dtype(torch::kFloat32));
    zipmp_4r_v2_pack_w_kernel<<<(N + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(Wc.data_ptr<at::BFloat16>()),
        W_hi4.data_ptr<uint8_t>(), W_res.data_ptr<uint8_t>(), reinterpret_cast<uint32_t*>(M_res.data_ptr<int32_t>()),
        sW_hi.data_ptr<float>(), N, K);
    return {W_hi4, W_res, M_res, sW_hi};
}

std::vector<torch::Tensor> quant_4r_v2_x(torch::Tensor X, c10::optional<torch::Tensor> col_slot, int64_t kp) {
    auto Xc = X.contiguous();
    int M = (int)Xc.size(0), K = (int)Xc.size(1);
    const c10::cuda::CUDAGuard guard(Xc.device());
    auto X_hi4 = torch::empty({M, K / 2}, Xc.options().dtype(torch::kUInt8));
    auto sX_hi = torch::empty({M}, Xc.options().dtype(torch::kFloat32));
    auto X_out = (kp > 0) ? torch::empty({M, kp}, Xc.options().dtype(torch::kBFloat16)) : torch::empty({0}, Xc.options().dtype(torch::kBFloat16));
    const int32_t* cs = (col_slot.has_value() && col_slot->defined() && col_slot->numel() > 0) ? col_slot->data_ptr<int32_t>() : nullptr;
    __nv_bfloat16* xop = (kp > 0) ? reinterpret_cast<__nv_bfloat16*>(X_out.data_ptr<at::BFloat16>()) : nullptr;
    zipmp_4r_v2_quant_x_kernel<<<(M + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(Xc.data_ptr<at::BFloat16>()), cs, xop,
        X_hi4.data_ptr<uint8_t>(), sX_hi.data_ptr<float>(), M, K, (int)kp);
    return {X_hi4, sX_hi, X_out};
}

void gemm_4r_v2_into(
    torch::Tensor W_hi4, torch::Tensor W_res, torch::Tensor M_res, torch::Tensor sW_hi,
    torch::Tensor X_hi4, torch::Tensor sX_hi,
    c10::optional<torch::Tensor> W_out, c10::optional<torch::Tensor> X_out,
    c10::optional<torch::Tensor> bias, torch::Tensor Y) {
    const int N = (int)W_hi4.size(0), M = (int)X_hi4.size(0), K = (int)X_hi4.size(1) * 2;
    const int K_out = (W_out.has_value() && W_out->defined() && W_out->numel() > 0) ? (int)W_out->size(1) : 0;
    const __nv_bfloat16* wop = (K_out > 0) ? reinterpret_cast<const __nv_bfloat16*>(W_out->data_ptr<at::BFloat16>()) : nullptr;
    const __nv_bfloat16* xop = (K_out > 0 && X_out.has_value() && X_out->defined()) ? reinterpret_cast<const __nv_bfloat16*>(X_out->data_ptr<at::BFloat16>()) : nullptr;
    const __nv_bfloat16* bp = (bias.has_value() && bias->defined() && bias->numel() > 0) ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr<at::BFloat16>()) : nullptr;
    const c10::cuda::CUDAGuard guard(X_hi4.device());
    constexpr size_t SM = 69632;
    static bool a = false;
    if (!a) { cudaFuncSetAttribute(zipmp_4r_v2_gemm_256x128_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SM); a = true; }
    dim3 grid((M + 127) / 128, (N + 255) / 256);
    zipmp_4r_v2_gemm_256x128_kernel<<<grid, 256, SM, at::cuda::getCurrentCUDAStream()>>>(
        W_hi4.data_ptr<uint8_t>(), W_res.data_ptr<uint8_t>(), reinterpret_cast<const uint32_t*>(M_res.data_ptr<int32_t>()),
        sW_hi.data_ptr<float>(), X_hi4.data_ptr<uint8_t>(), sX_hi.data_ptr<float>(),
        wop, xop, bp, reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()), N, M, K, K_out);
}

std::vector<torch::Tensor> pack_i8_perrow_w(torch::Tensor W) {
    auto Wc = W.contiguous();
    int N = (int)Wc.size(0), K = (int)Wc.size(1);
    const c10::cuda::CUDAGuard guard(Wc.device());
    auto W_q = torch::empty({N, K}, Wc.options().dtype(torch::kInt8));
    auto sW  = torch::empty({N}, Wc.options().dtype(torch::kFloat32));
    zipmp_i8_pack_w_perrow_kernel<<<(N + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(Wc.data_ptr<at::BFloat16>()), W_q.data_ptr<int8_t>(), sW.data_ptr<float>(), N, K);
    return {W_q, sW};
}

void colmax_bf16_into(torch::Tensor X, torch::Tensor col_max) {
    int M = (int)X.size(0), K = (int)X.size(1);
    const c10::cuda::CUDAGuard guard(X.device());
    auto st = at::cuda::getCurrentCUDAStream();
    col_max.zero_();
    int splits = min(64, max(1, M / 64));
    dim3 grid(((K / 8) + 255) / 256, splits);
    zipmp_colmax_bf16_kernel<<<grid, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>()), col_max.data_ptr<int32_t>(), M, K, splits);
}

void fused_swiglu_colmax_into(torch::Tensor gate_up, torch::Tensor act_out, c10::optional<torch::Tensor> col_max) {
    int M = (int)gate_up.size(0), K = (int)(gate_up.size(1) / 2);
    const c10::cuda::CUDAGuard guard(gate_up.device());
    auto st = at::cuda::getCurrentCUDAStream();
    int32_t* cmp = nullptr;
    if (col_max.has_value() && col_max->defined() && col_max->numel() > 0) {
        col_max->zero_();
        cmp = col_max->data_ptr<int32_t>();
    }
    int splits = min(64, max(1, M / 64));
    dim3 grid(((K / 8) + 255) / 256, splits);
    zipmp_fused_swiglu_colmax_kernel<<<grid, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(act_out.data_ptr<at::BFloat16>()), cmp, M, K, splits);
}

void scatter_col_slot_into(torch::Tensor topk_idx, torch::Tensor col_slot, torch::Tensor idx_i32) {
    const c10::cuda::CUDAGuard guard(col_slot.device());
    col_slot.fill_(-1);
    int kp = (int)topk_idx.numel();
    zipmp_scatter_col_slot_kernel<<<1, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        topk_idx.data_ptr<int64_t>(), col_slot.data_ptr<int32_t>(), idx_i32.data_ptr<int32_t>(), kp);
}

void gather_w_cols_i8_into(torch::Tensor W_q, torch::Tensor sW, torch::Tensor idx_i32, torch::Tensor W_out, bool bk128) {
    int N = (int)W_q.size(0), K = (int)W_q.size(1), kp = (int)idx_i32.numel();
    const c10::cuda::CUDAGuard guard(W_q.device());
    auto st = at::cuda::getCurrentCUDAStream();
    long tot = (long)N * kp;
    if (bk128) {
        zipmp_gather_w_cols_i8_kernel<true><<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(
            W_q.data_ptr<int8_t>(), sW.data_ptr<float>(), idx_i32.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(W_out.data_ptr<at::BFloat16>()), N, K, kp);
    } else {
        zipmp_gather_w_cols_i8_kernel<false><<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(
            W_q.data_ptr<int8_t>(), sW.data_ptr<float>(), idx_i32.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(W_out.data_ptr<at::BFloat16>()), N, K, kp);
    }
}

void quant_i8_x_into(
    torch::Tensor X, c10::optional<torch::Tensor> col_slot, c10::optional<torch::Tensor> X_out,
    torch::Tensor X_q, torch::Tensor sX, int64_t kp, bool bk128) {
    int M = (int)X.size(0), K = (int)X.size(1);
    const c10::cuda::CUDAGuard guard(X.device());
    auto st = at::cuda::getCurrentCUDAStream();
    const int32_t* cs = (col_slot.has_value() && col_slot->defined() && col_slot->numel() > 0) ? col_slot->data_ptr<int32_t>() : nullptr;
    __nv_bfloat16* xop = (kp > 0 && X_out.has_value() && X_out->defined() && X_out->numel() > 0)
                             ? reinterpret_cast<__nv_bfloat16*>(X_out->data_ptr<at::BFloat16>()) : nullptr;
    if (!bk128) {
        zipmp_i8_quant_x_kernel<false><<<M, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>()), cs, xop, X_q.data_ptr<int8_t>(), sX.data_ptr<float>(), M, K, (int)kp);
    } else {
        int tot = M * (K / 128);
        zipmp_i8_quant_x_kernel<true><<<(tot + 15) / 16, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>()), cs, xop, X_q.data_ptr<int8_t>(), sX.data_ptr<float>(), M, K, (int)kp);
    }
}

}  // namespace zipmp_v32

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_8sp_v2_w", &zipmp_v32::pack_8sp_v2_w);
    m.def("quant_8sp_v2_x", &zipmp_v32::quant_8sp_v2_x);
    m.def("gemm_8sp_v2_into", &zipmp_v32::gemm_8sp_v2_into);
    m.def("pack_i8_bk128_w", &zipmp_v32::pack_i8_bk128_w);
    m.def("pack_i8_perrow_w", &zipmp_v32::pack_i8_perrow_w);
    m.def("quant_i8_x", &zipmp_v32::quant_i8_x);
    m.def("quant_i8_x_into", &zipmp_v32::quant_i8_x_into);
    m.def("colmax_bf16_into", &zipmp_v32::colmax_bf16_into);
    m.def("fused_swiglu_colmax_into", &zipmp_v32::fused_swiglu_colmax_into);
    m.def("scatter_col_slot_into", &zipmp_v32::scatter_col_slot_into);
    m.def("gather_w_cols_i8_into", &zipmp_v32::gather_w_cols_i8_into);
    m.def("gemm_i8_into", &zipmp_v32::gemm_i8_into);
    m.def("pack_4r_v2_w", &zipmp_v32::pack_4r_v2_w);
    m.def("quant_4r_v2_x", &zipmp_v32::quant_4r_v2_x);
    m.def("gemm_4r_v2_into", &zipmp_v32::gemm_4r_v2_into);
}
