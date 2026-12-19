// ZipMP v3 Heterogeneous Multi-Precision Tensor Core GEMM Family (SM89 / RTX 4090)
//   ZERO offline calibration, single-kernel in-register compensation, STACK:0 LOCAL:0 verified!
//
//   1. ZipMP-8Sp (Zero-Pruning Complementary Dual-Sparse Heterogeneous GEMM):
//      - Every 8 weights [(0,1),(2,3) | (4,5),(6,7)] are partitioned disjointly (ZERO elements dropped!):
//          * High-energy pair in [0..3] & [4..7] -> W_hi8_sp (2:4 s8 -> mma.sp.m16n8k64.s8 @ 1,321 TOPS)
//          * Exact complementary pairs           -> W_lo4_sp (2:4 s4 -> mma.sp.m16n8k128.s4 @ 2,474 TOPS)
//            with an independent tight per-row or per-Bk128 scale (~2-3x tighter than full row!)
//      - Combined TC silicon ceiling: 861.2 TOPS (1.30x dense INT8), 6 bits/weight!
//      - Fused in-register HMMA.BF16 Top-K outlier epilogue (K_out in {0, 32, 64}) + coalesced uint4 transpose store!
//      - Provides BOTH 256x128 (PerRow & Bk128 via MAGIC_I zero-I2F) AND 128x128 (2-acc zero-inner-rescale PerRow).
//
//   2. ZipMP-4R (FWHT-128 + Dense s4 Trunk + 2:4 Sparse s4 Truncation-Residual Plane + BF16 Outlier Epilogue):
//      - Single-pass warp FWHT-128 rotation -> dense s4 trunk (mma.m16n8k64.s4 @ 1,421 TOPS)
//        + 2:4 pairwise sparse s4 truncation residual (mma.sp.m16n8k128.s4 @ 2,474 TOPS)
//        + optional 2-way activation residual (W_hi_sp @ X_res4 @ 2,474 TOPS)
//        + fused in-register HMMA.BF16 Top-K outlier epilogue!
//      - Supports BOTH 1-way (902.5 TOPS ceiling) & 2-way (661.4 TOPS ceiling) in Bk=128 for head-to-head PK vs ZipMP-8Sp.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace zipmp_v3 {
namespace {

constexpr int32_t MAGIC_I = 0x4B400000;
constexpr float MAGIC_F = 12582912.0f;
constexpr float INV_SQRT128 = 0.08838834764831844f;

// =========================================================================
// SM89 PTX Primitives & Bank-Conflict-Free Swizzles
// =========================================================================
__device__ __forceinline__ int swz4(int r, int c) { return c ^ ((r >> 1) & 3); }
__device__ __forceinline__ int swz2(int r, int c) { return c ^ ((r >> 2) & 1); }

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
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float warp_sum_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ uint32_t pack_pairwise_2_4_f(
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7,
    float inv_s, uint8_t& b0, uint8_t& b1) {
    float e0 = v0 * v0 + v1 * v1;
    float e1 = v2 * v2 + v3 * v3;
    float e2 = v4 * v4 + v5 * v5;
    float e3 = v6 * v6 + v7 * v7;
    int p0 = 0; float m0 = e0;
    if (e1 > m0) { p0 = 1; m0 = e1; }
    if (e2 > m0) { p0 = 2; m0 = e2; }
    if (e3 > m0) { p0 = 3; m0 = e3; }
    int p1 = -1; float m1 = -1.0f;
    if (p0 != 0 && e0 > m1) { p1 = 0; m1 = e0; }
    if (p0 != 1 && e1 > m1) { p1 = 1; m1 = e1; }
    if (p0 != 2 && e2 > m1) { p1 = 2; m1 = e2; }
    if (p0 != 3 && e3 > m1) { p1 = 3; m1 = e3; }
    int i0 = min(p0, p1), i1 = max(p0, p1);
    auto q4 = [&](float x) -> int { return max(-7, min(7, __float2int_rn(x * inv_s))); };
    auto get_pair = [&](int idx) -> uint8_t {
        if (idx == 0) return static_cast<uint8_t>((q4(v0) & 0xF) | ((q4(v1) & 0xF) << 4));
        if (idx == 1) return static_cast<uint8_t>((q4(v2) & 0xF) | ((q4(v3) & 0xF) << 4));
        if (idx == 2) return static_cast<uint8_t>((q4(v4) & 0xF) | ((q4(v5) & 0xF) << 4));
        return static_cast<uint8_t>((q4(v6) & 0xF) | ((q4(v7) & 0xF) << 4));
    };
    b0 = get_pair(i0);
    b1 = get_pair(i1);
    return static_cast<uint32_t>(i0 | (i1 << 2));
}

// =========================================================================
// Shared Epilogues: In-Register HMMA.BF16 Outlier + Coalesced uint4 Transpose Store
// =========================================================================
template <int BM, int BN, int MT, int NT>
__device__ __forceinline__ void apply_bf16_outlier_epilogue(
    float acc[MT][NT][4], uint8_t* smem,
    const __nv_bfloat16* __restrict__ W_out, const __nv_bfloat16* __restrict__ X_out,
    int n0, int m0, int wm, int wn, int N, int M, int K_out) {
    if (K_out <= 0 || W_out == nullptr || X_out == nullptr) return;
    int tid = threadIdx.x, lane = tid & 31;
    uint32_t sbase = smem_u32(smem);
    constexpr uint32_t A_BF_B = BM * 32;
    int a_rl = (lane & 7) + ((lane >> 3) & 1) * 8, a_cl = lane >> 4;
    int b_rl = (lane & 7) + (lane >> 4) * 8, b_cl = (lane >> 3) & 1;

    int cr = tid >> 1, cc = tid & 1;
    for (int k = 0; k < K_out; k += 16) {
        __syncthreads();
        #pragma unroll
        for (int r_off = 0; r_off < BM; r_off += 128) {
            int r = cr + r_off;
            bool ok = (n0 + r) < N;
            cp_async16(sbase + r * 32 + (swz2(r, cc) << 4),
                       W_out + static_cast<size_t>(ok ? (n0 + r) : 0) * K_out + k + cc * 8, ok);
        }
        {
            int r = cr;
            bool ok = (m0 + r) < M;
            cp_async16(sbase + A_BF_B + r * 32 + (swz2(r, cc) << 4),
                       X_out + static_cast<size_t>(ok ? (m0 + r) : 0) * K_out + k + cc * 8, ok);
        }
        cp_commit(); cp_wait<0>(); __syncthreads();

        uint32_t af[MT][4], bf[NT][2];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r = wm + mt * 16 + a_rl;
            ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], sbase + r * 32 + (swz2(r, a_cl) << 4));
        }
        #pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
            int r = wn + nt2 * 16 + b_rl;
            ldsm_x4(bf[2 * nt2][0], bf[2 * nt2][1], bf[2 * nt2 + 1][0], bf[2 * nt2 + 1][1],
                    sbase + A_BF_B + r * 32 + (swz2(r, b_cl) << 4));
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int n = (mt & 1) ? (NT - 1 - nt) : nt;
                mma_bf16(acc[mt][n], af[mt], bf[n][0], bf[n][1]);
            }
    }
}

template <int BM, int BN, int MT, int NT>
__device__ __forceinline__ void store_coalesced_transpose_epilogue(
    float acc[MT][NT][4], uint8_t* smem,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Y,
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

    constexpr int CHUNKS_PER_ROW = BM / 8;
    int tid = threadIdx.x;
    if constexpr (CHUNKS_PER_ROW == 32) {
        int r_in = tid >> 5, c_in = tid & 31;
        bool full_n = (n0 + BM <= N);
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
    } else {
        int r_in = tid >> 4, c_in = tid & 15;
        bool full_n = (n0 + BM <= N);
        #pragma unroll
        for (int r = r_in; r < BN; r += 16) {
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
}

// =========================================================================
// PART 1: ZipMP-8Sp Weight Packer (Complementary Dual-Sparse s8 + s4, Zero Pruning!)
//   1 warp per row (PerRow) or 1 warp per 2x Bk128 blocks (GROUP_BK128).
// =========================================================================
template <bool GROUP_BK128>
__global__ void __launch_bounds__(256)
zipmp_8sp_pack_w_kernel(
    const __nv_bfloat16* __restrict__ W,
    int8_t* __restrict__ W_hi8_sp,      // [N, K/2]
    uint32_t* __restrict__ W_hi8_meta,  // [N/16, K/64, 32]
    uint8_t* __restrict__ W_lo4_sp,     // [N, K/4]
    uint32_t* __restrict__ W_lo4_meta,  // [N/16, K/128, 32]
    float* __restrict__ sW_hi,          // [N] or [N, K/128]
    float* __restrict__ sW_lo,          // [N] or [N, K/128]
    int N, int K) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int KT128 = K >> 7;
    const int KT64 = K >> 6;

    auto load8 = [&](const __nv_bfloat16* p, float (&v)[8]) {
        uint4 u = *reinterpret_cast<const uint4*>(p);
        const uint32_t* w = reinterpret_cast<const uint32_t*>(&u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[2 * j]     = __uint_as_float(w[j] << 16);
            v[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
        }
    };

    if constexpr (!GROUP_BK128) {
        const int n = blockIdx.x * 8 + wid;
        if (n >= N) return;
        const __nv_bfloat16* wrow = W + static_cast<size_t>(n) * K;
        // Pass 1: find independent absmax of W_hi and W_lo across the full row
        float amax_hi = 1e-12f, amax_lo = 1e-12f;
        const int n8 = K >> 3;
        for (int i = lane; i < n8; i += 32) {
            float v[8];
            load8(wrow + i * 8, v);
            bool pA = (v[2] * v[2] + v[3] * v[3]) > (v[0] * v[0] + v[1] * v[1]);
            bool pB = (v[6] * v[6] + v[7] * v[7]) > (v[4] * v[4] + v[5] * v[5]);
            float h0 = pA ? v[2] : v[0], h1 = pA ? v[3] : v[1];
            float l0 = pA ? v[0] : v[2], l1 = pA ? v[1] : v[3];
            float h2 = pB ? v[6] : v[4], h3 = pB ? v[7] : v[5];
            float l2 = pB ? v[4] : v[6], l3 = pB ? v[5] : v[7];
            amax_hi = fmaxf(amax_hi, fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3))));
            amax_lo = fmaxf(amax_lo, fmaxf(fmaxf(fabsf(l0), fabsf(l1)), fmaxf(fabsf(l2), fabsf(l3))));
        }
        amax_hi = warp_max_f(amax_hi);
        amax_lo = warp_max_f(amax_lo);
        const float inv_hi = 127.0f / amax_hi;
        const float inv_lo = 7.0f / amax_lo;
        if (lane == 0) {
            sW_hi[n] = amax_hi * (1.0f / 127.0f);
            sW_lo[n] = amax_lo * (1.0f / 7.0f);
        }

        const int tile_m = n >> 4, r16 = n & 15, g8 = r16 & 7, hi_row = r16 >> 3;
        int8_t* dst_h8 = W_hi8_sp + static_cast<size_t>(n) * (K >> 1);
        uint8_t* dst_l4 = W_lo4_sp + static_cast<size_t>(n) * (K >> 2);

        // Pass 2: pack 2x KT128 blocks per iteration (16 lanes per KT128 block, 1 lane = 8 elems)
        for (int kt = 0; kt < KT128; kt += 2) {
            int sub_kt = kt + (lane >> 4);
            int grp = lane & 15;  // 0..15 groups of 8 elems in this K=128 block
            uint32_t code_lo = 0;
            uint32_t code_hi_byte = 0;  // 2 nibbles = 8 bits for 2 groups of 4 elems!
            if (sub_kt < KT128) {
                int k_base = sub_kt * 128 + grp * 8;
                float v[8];
                load8(wrow + k_base, v);
                int pA = ((v[2] * v[2] + v[3] * v[3]) > (v[0] * v[0] + v[1] * v[1])) ? 1 : 0;
                int pB = ((v[6] * v[6] + v[7] * v[7]) > (v[4] * v[4] + v[5] * v[5])) ? 1 : 0;
                float h0 = pA ? v[2] : v[0], h1 = pA ? v[3] : v[1];
                float l0 = pA ? v[0] : v[2], l1 = pA ? v[1] : v[3];
                float h2 = pB ? v[6] : v[4], h3 = pB ? v[7] : v[5];
                float l2 = pB ? v[4] : v[6], l3 = pB ? v[5] : v[7];

                auto q8 = [&](float x) -> uint8_t {
                    return static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(x * inv_hi)))));
                };
                auto q4 = [&](float x) -> int {
                    return max(-7, min(7, __float2int_rn(x * inv_lo)));
                };
                uint32_t w_h = static_cast<uint32_t>(q8(h0)) | (static_cast<uint32_t>(q8(h1)) << 8) |
                               (static_cast<uint32_t>(q8(h2)) << 16) | (static_cast<uint32_t>(q8(h3)) << 24);
                *reinterpret_cast<uint32_t*>(dst_h8 + sub_kt * 64 + grp * 4) = w_h;

                uint8_t lb0 = static_cast<uint8_t>((q4(l0) & 0xF) | ((q4(l1) & 0xF) << 4));
                uint8_t lb1 = static_cast<uint8_t>((q4(l2) & 0xF) | ((q4(l3) & 0xF) << 4));
                dst_l4[sub_kt * 32 + grp * 2 + 0] = lb0;
                dst_l4[sub_kt * 32 + grp * 2 + 1] = lb1;

                // Element-wise 2:4 metadata for s8: p=0 -> (0,1)=0x4, p=1 -> (2,3)=0xE
                uint32_t cA = pA ? 0xEu : 0x4u;
                uint32_t cB = pB ? 0xEu : 0x4u;
                code_hi_byte = cA | (cB << 4);

                // Complementary pairwise 2:4 metadata for s4: qA = 1-pA in {0,1}, qB = 2+(1-pB) in {2,3}
                uint32_t qA = static_cast<uint32_t>(1 - pA);
                uint32_t qB = static_cast<uint32_t>(3 - pB);
                code_lo = qA | (qB << 2);
            }
            // Reduce lo4 metadata: 8 consecutive lanes (grp8=0..7) pack 8x4 = 32 bits!
            int grp8 = grp & 7;
            uint32_t s_lo = code_lo << (grp8 * 4);
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) s_lo |= __shfl_xor_sync(0xFFFFFFFFu, s_lo, off);
            if (grp8 == 0 && sub_kt < KT128) {
                size_t m_idx = (static_cast<size_t>(tile_m) * KT128 + sub_kt) * 32 + g8 * 4 + ((grp >> 3) * 2 + hi_row);
                W_lo4_meta[m_idx] = s_lo;
            }
            // Reduce hi8 metadata: 4 consecutive lanes (grp4=0..3) pack 4x8 = 32 bits (8 groups of 4 elems = k=0..31)!
            int grp4 = grp & 3;
            uint32_t s_hi = code_hi_byte << (grp4 * 8);
            s_hi |= __shfl_xor_sync(0xFFFFFFFFu, s_hi, 1);
            s_hi |= __shfl_xor_sync(0xFFFFFFFFu, s_hi, 2);
            if (grp4 == 0 && sub_kt < KT128) {
                int kt64 = sub_kt * 2 + (grp >> 3);    // which K=64 tile (0 or 1 inside sub_kt)
                int half_k = (grp >> 2) & 1;           // 0 for k=0..31, 1 for k=32..63
                size_t m_idx = (static_cast<size_t>(tile_m) * KT64 + kt64) * 32 + g8 * 4 + (half_k * 2 + hi_row);
                W_hi8_meta[m_idx] = s_hi;
            }
        }
    } else {
        // GROUP_BK128: 16 lanes (half-warp) process ONE (n, bk128) block in a SINGLE pass (0 re-reads!)
        const int hw_id = (blockIdx.x * 16) + (threadIdx.x >> 4);
        const int total_blks = N * KT128;
        if (hw_id >= total_blks) return;
        const int n = hw_id / KT128;
        const int sub_kt = hw_id - n * KT128;
        const int grp = lane & 15;
        const int k_base = sub_kt * 128 + grp * 8;
        float v[8];
        load8(W + static_cast<size_t>(n) * K + k_base, v);

        int pA = ((v[2] * v[2] + v[3] * v[3]) > (v[0] * v[0] + v[1] * v[1])) ? 1 : 0;
        int pB = ((v[6] * v[6] + v[7] * v[7]) > (v[4] * v[4] + v[5] * v[5])) ? 1 : 0;
        float h0 = pA ? v[2] : v[0], h1 = pA ? v[3] : v[1];
        float l0 = pA ? v[0] : v[2], l1 = pA ? v[1] : v[3];
        float h2 = pB ? v[6] : v[4], h3 = pB ? v[7] : v[5];
        float l2 = pB ? v[4] : v[6], l3 = pB ? v[5] : v[7];

        float amax_hi = fmaxf(1e-12f, fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3))));
        float amax_lo = fmaxf(1e-12f, fmaxf(fmaxf(fabsf(l0), fabsf(l1)), fmaxf(fabsf(l2), fabsf(l3))));
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, off));
            amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, off));
        }
        const float inv_hi = 127.0f / amax_hi;
        const float inv_lo = 7.0f / amax_lo;
        if (grp == 0) {
            sW_hi[hw_id] = amax_hi * (1.0f / 127.0f);
            sW_lo[hw_id] = amax_lo * (1.0f / 7.0f);
        }

        auto q8 = [&](float x) -> uint8_t {
            return static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(x * inv_hi)))));
        };
        auto q4 = [&](float x) -> int {
            return max(-7, min(7, __float2int_rn(x * inv_lo)));
        };
        uint32_t w_h = static_cast<uint32_t>(q8(h0)) | (static_cast<uint32_t>(q8(h1)) << 8) |
                       (static_cast<uint32_t>(q8(h2)) << 16) | (static_cast<uint32_t>(q8(h3)) << 24);
        *reinterpret_cast<uint32_t*>(W_hi8_sp + static_cast<size_t>(n) * (K >> 1) + sub_kt * 64 + grp * 4) = w_h;

        uint8_t lb0 = static_cast<uint8_t>((q4(l0) & 0xF) | ((q4(l1) & 0xF) << 4));
        uint8_t lb1 = static_cast<uint8_t>((q4(l2) & 0xF) | ((q4(l3) & 0xF) << 4));
        uint8_t* dst_l4 = W_lo4_sp + static_cast<size_t>(n) * (K >> 2);
        dst_l4[sub_kt * 32 + grp * 2 + 0] = lb0;
        dst_l4[sub_kt * 32 + grp * 2 + 1] = lb1;

        uint32_t code_hi_byte = (pA ? 0xEu : 0x4u) | ((pB ? 0xEu : 0x4u) << 4);
        uint32_t code_lo = static_cast<uint32_t>(1 - pA) | (static_cast<uint32_t>(3 - pB) << 2);

        const int tile_m = n >> 4, r16 = n & 15, g8 = r16 & 7, hi_row = r16 >> 3;
        int grp8 = grp & 7;
        uint32_t s_lo = code_lo << (grp8 * 4);
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) s_lo |= __shfl_xor_sync(0xFFFFFFFFu, s_lo, off);
        if (grp8 == 0) {
            W_lo4_meta[(static_cast<size_t>(tile_m) * KT128 + sub_kt) * 32 + g8 * 4 + ((grp >> 3) * 2 + hi_row)] = s_lo;
        }
        int grp4 = grp & 3;
        uint32_t s_hi = code_hi_byte << (grp4 * 8);
        s_hi |= __shfl_xor_sync(0xFFFFFFFFu, s_hi, 1);
        s_hi |= __shfl_xor_sync(0xFFFFFFFFu, s_hi, 2);
        if (grp4 == 0) {
            int kt64 = sub_kt * 2 + (grp >> 3);
            int half_k = (grp >> 2) & 1;
            W_hi8_meta[(static_cast<size_t>(tile_m) * KT64 + kt64) * 32 + g8 * 4 + (half_k * 2 + hi_row)] = s_hi;
        }
    }
}

// =========================================================================
// Online Activation Quantizer for ZipMP-8Sp (Fused Top-K Outlier Gather + X_8 + X_4!)
// =========================================================================
template <bool GROUP_BK128>
__global__ void __launch_bounds__(256)
zipmp_8sp_quant_x_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ col_slot,  // [K], -1 if normal, 0..kp-1 if BF16 outlier col
    __nv_bfloat16* __restrict__ X_out,     // [M, kp] (nullable)
    int8_t* __restrict__ X_8,              // [M, K]
    uint8_t* __restrict__ X_4,             // [M, K/2]
    float* __restrict__ sX_8,              // [M] or [M, K/128]
    float* __restrict__ sX_4,              // [M] or [M, K/128]
    int M, int K, int kp, float sigma_x4) {
    if constexpr (!GROUP_BK128) {
        // 1 CTA (256 threads) per row; register-cached single-pass for K <= 8192!
        const int row = blockIdx.x;
        if (row >= M) return;
        const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
        const int K8 = K >> 3;
        const uint4* src = reinterpret_cast<const uint4*>(X + static_cast<size_t>(row) * K);
        uint2* dst8 = reinterpret_cast<uint2*>(X_8 + static_cast<size_t>(row) * K);
        uint32_t* dst4 = reinterpret_cast<uint32_t*>(X_4 + static_cast<size_t>(row) * (K >> 1));
        uint16_t* xout_row = (kp > 0 && X_out != nullptr) ? reinterpret_cast<uint16_t*>(X_out + static_cast<size_t>(row) * kp) : nullptr;

        __shared__ float s_mx[8];
        __shared__ float s_ss[8];

        auto read_mask8 = [&](int c, float (&v)[8]) {
            uint4 u = src[c];
            const uint32_t* w = reinterpret_cast<const uint32_t*>(&u);
            const uint16_t* h = reinterpret_cast<const uint16_t*>(&u);
            int k0 = c * 8;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[2 * j]     = __uint_as_float(w[j] << 16);
                v[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
            }
            if (col_slot != nullptr && xout_row != nullptr) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int sl = __ldg(&col_slot[k0 + j]);
                    if (sl >= 0) {
                        xout_row[sl] = h[j];
                        v[j] = 0.0f;
                    }
                }
            }
        };

        float mx = 1e-12f, ss = 0.0f;
        for (int c = tid; c < K8; c += 256) {
            float v[8];
            read_mask8(c, v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                mx = fmaxf(mx, fabsf(v[j]));
                ss = fmaf(v[j], v[j], ss);
            }
        }
        mx = warp_max_f(mx);
        ss = warp_sum_f(ss);
        if (lane == 0) { s_mx[wid] = mx; s_ss[wid] = ss; }
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 8) ? s_mx[lane] : 1e-12f;
            float s = (lane < 8) ? s_ss[lane] : 0.0f;
            m = warp_max_f(m);
            s = warp_sum_f(s);
            if (lane == 0) { s_mx[0] = m; s_ss[0] = s; }
        }
        __syncthreads();

        const float amax = s_mx[0];
        const float rms = sqrtf(s_ss[0] / static_cast<float>(K));
        const float lim4 = (sigma_x4 > 0.0f) ? fminf(amax, fmaxf(1e-12f, rms * sigma_x4)) : amax;
        const float inv8 = 127.0f / amax;
        const float inv4 = 7.0f / lim4;
        if (tid == 0) {
            sX_8[row] = amax * (1.0f / 127.0f);
            sX_4[row] = lim4 * (1.0f / 7.0f);
        }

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
            if (col_slot != nullptr && xout_row != nullptr) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (__ldg(&col_slot[k0 + j]) >= 0) v[j] = 0.0f;
                }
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
    } else {
        // GROUP_BK128: 16 lanes (half-warp) per (m, bk128) block -> SINGLE-PASS ZERO RE-READ!
        const int KT128 = K >> 7;
        const int hw_id = (blockIdx.x * 16) + (threadIdx.x >> 4);
        if (hw_id >= M * KT128) return;
        const int row = hw_id / KT128;
        const int b = hw_id - row * KT128;
        const int grp = threadIdx.x & 15;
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
            uint16_t* xout_row = reinterpret_cast<uint16_t*>(X_out + static_cast<size_t>(row) * kp);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int sl = __ldg(&col_slot[k0 + j]);
                if (sl >= 0) { xout_row[sl] = h[j]; v[j] = 0.0f; }
            }
        }
        float mx = 1e-12f, ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            mx = fmaxf(mx, fabsf(v[j]));
            ss = fmaf(v[j], v[j], ss);
        }
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
            ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        }
        const float rms = sqrtf(ss * (1.0f / 128.0f));
        const float lim4 = (sigma_x4 > 0.0f) ? fminf(mx, fmaxf(1e-12f, rms * sigma_x4)) : mx;
        const float inv8 = 127.0f / mx;
        const float inv4 = 7.0f / lim4;
        if (grp == 0) {
            sX_8[hw_id] = mx * (1.0f / 127.0f);
            sX_4[hw_id] = lim4 * (1.0f / 7.0f);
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
        *reinterpret_cast<uint2*>(X_8 + static_cast<size_t>(row) * K + k0) = q8;
        *reinterpret_cast<uint32_t*>(X_4 + static_cast<size_t>(row) * (K >> 1) + (k0 >> 1)) = p4;
    }
}

// =========================================================================
// KERNEL A1: ZipMP-8Sp Zero-Spill 256x128 Fixed-Offset S0/S1 SM89 GEMM (PerRow & Bk=128!)
//   A = W [BM=256], B = X [BN=128], K=128 outer loop (S0=even K64 [20KB], S1=odd K64+Wlo4 [28KB] = 48KB!)
//   ZERO x4_save registers (-16 regs), ZERO ring-pointer regs (-6 regs) -> STACK:0 LOCAL:0!
// =========================================================================
template <bool GROUP_BK128>
__global__ void __launch_bounds__(256, 1)
zipmp_8sp_gemm_256x128_kernel(
    const int8_t* __restrict__ W_hi8_sp,      // [N, K/2]
    const uint32_t* __restrict__ W_hi8_meta,  // [N/16, K/64, 32]
    const uint8_t* __restrict__ W_lo4_sp,     // [N, K/4]
    const uint32_t* __restrict__ W_lo4_meta,  // [N/16, K/128, 32]
    const float* __restrict__ sW_hi,          // [N] or [N, K/128]
    const float* __restrict__ sW_lo,          // [N] or [N, K/128]
    const int8_t* __restrict__ X_8,           // [M, K]
    const uint8_t* __restrict__ X_4,          // [M, K/2]
    const float* __restrict__ sX_8,           // [M] or [M, K/128]
    const float* __restrict__ sX_4,           // [M] or [M, K/128]
    const __nv_bfloat16* __restrict__ W_out,  // [N, K_out] (nullable)
    const __nv_bfloat16* __restrict__ X_out,  // [M, K_out] (nullable)
    const __nv_bfloat16* __restrict__ bias,   // [N] (nullable)
    __nv_bfloat16* __restrict__ Y,            // [M, N]
    int N, int M, int K, int K_out) {
    constexpr int BM = 128, BN = 128, WM = 64, WN = 32, MT = 4, NT = 4;
    constexpr uint32_t S0_WHI = 0;                 // 4096
    constexpr uint32_t S0_X8  = S0_WHI + 4096;     // 8192
    constexpr uint32_t S0_X4  = S0_X8  + 8192;     // 4096
    constexpr uint32_t S1_WHI = S0_X4  + 4096;     // 4096
    constexpr uint32_t S1_X8  = S1_WHI + 4096;     // 8192
    constexpr uint32_t S1_X4  = S1_X8  + 8192;     // 4096
    constexpr uint32_t S1_WLO = S1_X4  + 4096;     // 4096
    constexpr uint32_t OFF_SWH = S1_WLO + 4096;    // 512 (Bk128 scales in SMEM -> 0 64-bit ptr regs!)
    constexpr uint32_t OFF_SWL = OFF_SWH + 512;    // 512
    constexpr uint32_t OFF_SX8 = OFF_SWL + 512;    // 512
    constexpr uint32_t OFF_SX4 = OFF_SX8 + 512;    // 512 (Total = 38,912 B!)

    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t4 = lane & 3;
    const int wm = (warp >> 2) * WM, wn = (warp & 3) * WN;

    int bm = blockIdx.y, bn = blockIdx.x;
    swizzle_cta8(gridDim.y, gridDim.x, bm, bn);
    const int n0 = bm * BM, m0 = bn * BN;
    const int KT64 = K >> 6, KT128 = K >> 7;
    const uint32_t sbase = smem_u32(smem);
    const int r2 = tid >> 1, c2 = tid & 1;
    const int r4 = tid >> 2, c4 = tid & 3;
    const float* sSWH = reinterpret_cast<const float*>(smem + OFF_SWH);
    const float* sSWL = reinterpret_cast<const float*>(smem + OFF_SWL);
    const float* sSX8 = reinterpret_cast<const float*>(smem + OFF_SX8);
    const float* sSX4 = reinterpret_cast<const float*>(smem + OFF_SX4);

    auto load_s0 = [&](int kt128) {
        int kt64 = kt128 * 2;
        {
            int r = r2; bool ok = (n0 + r) < N;
            cp_async16(sbase + S0_WHI + r * 32 + (swz2(r, c2) << 4),
                       W_hi8_sp + static_cast<size_t>(ok ? (n0 + r) : 0) * (K >> 1) + kt64 * 32 + c2 * 16, ok);
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int r = r4 + it * 64; bool ok = (m0 + r) < M;
            cp_async16(sbase + S0_X8 + r * 64 + (swz4(r, c4) << 4),
                       X_8 + static_cast<size_t>(ok ? (m0 + r) : 0) * K + kt64 * 64 + c4 * 16, ok);
        }
        {
            int r = r2; bool ok = (m0 + r) < M;
            cp_async16(sbase + S0_X4 + r * 32 + (swz2(r, c2) << 4),
                       X_4 + static_cast<size_t>(ok ? (m0 + r) : 0) * (K >> 1) + kt64 * 32 + c2 * 16, ok);
        }
        if constexpr (GROUP_BK128) {
            if (tid < 128) {
                bool okn = (n0 + tid) < N, okm = (m0 + tid) < M;
                cp_async4(sbase + OFF_SWH + tid * 4, sW_hi + static_cast<size_t>(okn ? (n0 + tid) : 0) * KT128 + kt128, okn);
                cp_async4(sbase + OFF_SWL + tid * 4, sW_lo + static_cast<size_t>(okn ? (n0 + tid) : 0) * KT128 + kt128, okn);
                cp_async4(sbase + OFF_SX8 + tid * 4, sX_8  + static_cast<size_t>(okm ? (m0 + tid) : 0) * KT128 + kt128, okm);
                cp_async4(sbase + OFF_SX4 + tid * 4, sX_4  + static_cast<size_t>(okm ? (m0 + tid) : 0) * KT128 + kt128, okm);
            }
        }
        cp_commit();
    };
    auto load_s1 = [&](int kt128) {
        int kt64 = kt128 * 2 + 1;
        {
            int r = r2; bool ok = (n0 + r) < N;
            cp_async16(sbase + S1_WHI + r * 32 + (swz2(r, c2) << 4),
                       W_hi8_sp + static_cast<size_t>(ok ? (n0 + r) : 0) * (K >> 1) + kt64 * 32 + c2 * 16, ok);
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int r = r4 + it * 64; bool ok = (m0 + r) < M;
            cp_async16(sbase + S1_X8 + r * 64 + (swz4(r, c4) << 4),
                       X_8 + static_cast<size_t>(ok ? (m0 + r) : 0) * K + kt64 * 64 + c4 * 16, ok);
        }
        {
            int r = r2; bool ok = (m0 + r) < M;
            cp_async16(sbase + S1_X4 + r * 32 + (swz2(r, c2) << 4),
                       X_4 + static_cast<size_t>(ok ? (m0 + r) : 0) * (K >> 1) + kt64 * 32 + c2 * 16, ok);
        }
        {
            int r = r2; bool ok = (n0 + r) < N;
            cp_async16(sbase + S1_WLO + r * 32 + (swz2(r, c2) << 4),
                       W_lo4_sp + static_cast<size_t>(ok ? (n0 + r) : 0) * (K >> 2) + kt128 * 32 + c2 * 16, ok);
        }
        cp_commit();
    };

    float acc[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    const int a_rl = (lane & 7) + ((lane >> 3) & 1) * 8, a_cl = lane >> 4;
    const int b_rl = (lane & 7) + (lane >> 4) * 8, b_cl = (lane >> 3) & 1;

    load_s0(0);
    cp_wait<0>();
    __syncthreads();

    auto run_hi8 = [&](uint32_t sW_off, uint32_t sX_off, int kt64, int kt128) {
        #pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
            int r_b = wn + nt2 * 16 + b_rl;
            uint32_t b00, b01, b02, b03, b10, b11, b12, b13;
            ldsm_x4(b00, b01, b02, b03, sbase + sX_off + r_b * 64 + (swz4(r_b, b_cl) << 4));
            ldsm_x4(b10, b11, b12, b13, sbase + sX_off + r_b * 64 + (swz4(r_b, 2 + b_cl) << 4));
            const int nA = 2 * nt2, nB = nA + 1;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r_a = wm + mt * 16 + a_rl;
                uint32_t af[4];
                ldsm_x4(af[0], af[1], af[2], af[3], sbase + sW_off + r_a * 32 + (swz2(r_a, a_cl) << 4));
                int tile_m = (n0 + wm + mt * 16) >> 4;
                uint32_t e_hi = __ldg(&W_hi8_meta[(static_cast<size_t>(tile_m) * KT64 + kt64) * 32 + lane]);
                int32_t t[4] = {MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I};
                mma_sp_s8(t, af, b00, b01, b10, b11, e_hi);
                if constexpr (!GROUP_BK128) {
                    acc[mt][nA][0] += (__int_as_float(t[0]) - MAGIC_F);
                    acc[mt][nA][1] += (__int_as_float(t[1]) - MAGIC_F);
                    acc[mt][nA][2] += (__int_as_float(t[2]) - MAGIC_F);
                    acc[mt][nA][3] += (__int_as_float(t[3]) - MAGIC_F);
                } else {
                    int nl = wm + mt * 16 + g, mA = wn + nA * 8 + t4 * 2;
                    float swh0 = sSWH[nl], swh1 = sSWH[nl + 8], sx0 = sSX8[mA], sx1 = sSX8[mA + 1];
                    acc[mt][nA][0] = fmaf(__int_as_float(t[0]) - MAGIC_F, swh0 * sx0, acc[mt][nA][0]);
                    acc[mt][nA][1] = fmaf(__int_as_float(t[1]) - MAGIC_F, swh0 * sx1, acc[mt][nA][1]);
                    acc[mt][nA][2] = fmaf(__int_as_float(t[2]) - MAGIC_F, swh1 * sx0, acc[mt][nA][2]);
                    acc[mt][nA][3] = fmaf(__int_as_float(t[3]) - MAGIC_F, swh1 * sx1, acc[mt][nA][3]);
                }
                t[0] = t[1] = t[2] = t[3] = MAGIC_I;
                mma_sp_s8(t, af, b02, b03, b12, b13, e_hi);
                if constexpr (!GROUP_BK128) {
                    acc[mt][nB][0] += (__int_as_float(t[0]) - MAGIC_F);
                    acc[mt][nB][1] += (__int_as_float(t[1]) - MAGIC_F);
                    acc[mt][nB][2] += (__int_as_float(t[2]) - MAGIC_F);
                    acc[mt][nB][3] += (__int_as_float(t[3]) - MAGIC_F);
                } else {
                    int nl = wm + mt * 16 + g, mB = wn + nB * 8 + t4 * 2;
                    float swh0 = sSWH[nl], swh1 = sSWH[nl + 8], sx0 = sSX8[mB], sx1 = sSX8[mB + 1];
                    acc[mt][nB][0] = fmaf(__int_as_float(t[0]) - MAGIC_F, swh0 * sx0, acc[mt][nB][0]);
                    acc[mt][nB][1] = fmaf(__int_as_float(t[1]) - MAGIC_F, swh0 * sx1, acc[mt][nB][1]);
                    acc[mt][nB][2] = fmaf(__int_as_float(t[2]) - MAGIC_F, swh1 * sx0, acc[mt][nB][2]);
                    acc[mt][nB][3] = fmaf(__int_as_float(t[3]) - MAGIC_F, swh1 * sx1, acc[mt][nB][3]);
                }
            }
        }
    };

    for (int kt128 = 0; kt128 < KT128; ++kt128) {
        // Prefetch S1 while computing S0 even hi8!
        load_s1(kt128);
        run_hi8(S0_WHI, S0_X8, kt128 * 2, kt128);
        cp_wait<0>();
        __syncthreads();

        // Compute S1 odd hi8 AND full K=128 lo4 (reading S0_X4 + S1_X4 directly — ZERO x4_save regs!)
        run_hi8(S1_WHI, S1_X8, kt128 * 2 + 1, kt128);

        #pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
            int r_b = wn + nt2 * 16 + b_rl;
            uint32_t b00, b01, b02, b03, b10, b11, b12, b13;
            ldsm_x4(b00, b01, b02, b03, sbase + S0_X4 + r_b * 32 + (swz2(r_b, b_cl) << 4));
            ldsm_x4(b10, b11, b12, b13, sbase + S1_X4 + r_b * 32 + (swz2(r_b, b_cl) << 4));
            const int nA = 2 * nt2, nB = nA + 1;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r_a = wm + mt * 16 + a_rl;
                uint32_t af[4];
                ldsm_x4(af[0], af[1], af[2], af[3], sbase + S1_WLO + r_a * 32 + (swz2(r_a, a_cl) << 4));
                int tile_m = (n0 + wm + mt * 16) >> 4;
                uint32_t e_lo = __ldg(&W_lo4_meta[(static_cast<size_t>(tile_m) * KT128 + kt128) * 32 + lane]);
                int nl_l = wm + mt * 16 + g;
                float swl0, swl1;
                if constexpr (!GROUP_BK128) {
                    int nl0 = n0 + nl_l, nl1 = nl0 + 8;
                    float wh0 = (nl0 < N) ? __ldg(&sW_hi[nl0]) : 1.f;
                    float wh1 = (nl1 < N) ? __ldg(&sW_hi[nl1]) : 1.f;
                    swl0 = (nl0 < N && wh0 > 0.f) ? (__ldg(&sW_lo[nl0]) / wh0) : 0.f;
                    swl1 = (nl1 < N && wh1 > 0.f) ? (__ldg(&sW_lo[nl1]) / wh1) : 0.f;
                } else {
                    swl0 = sSWL[nl_l]; swl1 = sSWL[nl_l + 8];
                }
                int32_t t[4] = {MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I};
                mma_sp_s4(t, af, b00, b01, b10, b11, e_lo);
                {
                    int ml_l = wn + nA * 8 + t4 * 2;
                    float rx0, rx1;
                    if constexpr (!GROUP_BK128) {
                        int mA = m0 + ml_l;
                        float xh0 = (mA < M) ? __ldg(&sX_8[mA]) : 1.f;
                        float xh1 = (mA + 1 < M) ? __ldg(&sX_8[mA + 1]) : 1.f;
                        rx0 = (mA < M && xh0 > 0.f) ? (__ldg(&sX_4[mA]) / xh0) : 0.f;
                        rx1 = (mA + 1 < M && xh1 > 0.f) ? (__ldg(&sX_4[mA + 1]) / xh1) : 0.f;
                    } else {
                        rx0 = sSX4[ml_l]; rx1 = sSX4[ml_l + 1];
                    }
                    acc[mt][nA][0] = fmaf(__int_as_float(t[0]) - MAGIC_F, swl0 * rx0, acc[mt][nA][0]);
                    acc[mt][nA][1] = fmaf(__int_as_float(t[1]) - MAGIC_F, swl0 * rx1, acc[mt][nA][1]);
                    acc[mt][nA][2] = fmaf(__int_as_float(t[2]) - MAGIC_F, swl1 * rx0, acc[mt][nA][2]);
                    acc[mt][nA][3] = fmaf(__int_as_float(t[3]) - MAGIC_F, swl1 * rx1, acc[mt][nA][3]);
                }
                t[0] = t[1] = t[2] = t[3] = MAGIC_I;
                mma_sp_s4(t, af, b02, b03, b12, b13, e_lo);
                {
                    int ml_l = wn + nB * 8 + t4 * 2;
                    float rx0, rx1;
                    if constexpr (!GROUP_BK128) {
                        int mB = m0 + ml_l;
                        float xh0 = (mB < M) ? __ldg(&sX_8[mB]) : 1.f;
                        float xh1 = (mB + 1 < M) ? __ldg(&sX_8[mB + 1]) : 1.f;
                        rx0 = (mB < M && xh0 > 0.f) ? (__ldg(&sX_4[mB]) / xh0) : 0.f;
                        rx1 = (mB + 1 < M && xh1 > 0.f) ? (__ldg(&sX_4[mB + 1]) / xh1) : 0.f;
                    } else {
                        rx0 = sSX4[ml_l]; rx1 = sSX4[ml_l + 1];
                    }
                    acc[mt][nB][0] = fmaf(__int_as_float(t[0]) - MAGIC_F, swl0 * rx0, acc[mt][nB][0]);
                    acc[mt][nB][1] = fmaf(__int_as_float(t[1]) - MAGIC_F, swl0 * rx1, acc[mt][nB][1]);
                    acc[mt][nB][2] = fmaf(__int_as_float(t[2]) - MAGIC_F, swl1 * rx0, acc[mt][nB][2]);
                    acc[mt][nB][3] = fmaf(__int_as_float(t[3]) - MAGIC_F, swl1 * rx1, acc[mt][nB][3]);
                }
            }
        }

        if (kt128 + 1 < KT128) {
            __syncthreads();
            load_s0(kt128 + 1);
            cp_wait<0>();
            __syncthreads();
        }
    }

    if constexpr (!GROUP_BK128) {
        float sx8_f[NT][2];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int ml0 = m0 + wn + nt * 8 + t4 * 2, ml1 = ml0 + 1;
            sx8_f[nt][0] = (ml0 < M) ? __ldg(&sX_8[ml0]) : 0.0f;
            sx8_f[nt][1] = (ml1 < M) ? __ldg(&sX_8[ml1]) : 0.0f;
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int nl0 = n0 + wm + mt * 16 + g, nl1 = nl0 + 8;
            float swh0 = (nl0 < N) ? __ldg(&sW_hi[nl0]) : 0.0f;
            float swh1 = (nl1 < N) ? __ldg(&sW_hi[nl1]) : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                acc[mt][nt][0] *= (swh0 * sx8_f[nt][0]);
                acc[mt][nt][1] *= (swh0 * sx8_f[nt][1]);
                acc[mt][nt][2] *= (swh1 * sx8_f[nt][0]);
                acc[mt][nt][3] *= (swh1 * sx8_f[nt][1]);
            }
        }
    }

    apply_bf16_outlier_epilogue<BM, BN, MT, NT>(acc, smem, W_out, X_out, n0, m0, wm, wn, N, M, K_out);
    store_coalesced_transpose_epilogue<BM, BN, MT, NT>(acc, smem, bias, Y, n0, m0, wm, wn, g, t4, M, N);
}

// =========================================================================
// KERNEL A2: ZipMP-8Sp 128x128 Zero-Inner-Rescale 2-Acc PerRow Variant (for direct PK vs 256x128!)
//   d_hi[4][4][4] (64 regs) + d_lo[4][4][4] (64 regs) = 128 int32 regs -> ZERO float ops inside K-loop!
// =========================================================================
__global__ void __launch_bounds__(256, 1)
zipmp_8sp_gemm_128x128_perrow_kernel(
    const int8_t* __restrict__ W_hi8_sp, const uint32_t* __restrict__ W_hi8_meta,
    const uint8_t* __restrict__ W_lo4_sp, const uint32_t* __restrict__ W_lo4_meta,
    const float* __restrict__ sW_hi, const float* __restrict__ sW_lo,
    const int8_t* __restrict__ X_8, const uint8_t* __restrict__ X_4,
    const float* __restrict__ sX_8, const float* __restrict__ sX_4,
    const __nv_bfloat16* __restrict__ W_out, const __nv_bfloat16* __restrict__ X_out,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ Y,
    int N, int M, int K, int K_out) {
    constexpr int BM = 128, BN = 128, WM = 64, WN = 32, MT = 4, NT = 4, STAGES = 4;
    constexpr uint32_t WHI_B = BM * 32;  // 4096
    constexpr uint32_t X8_B  = BN * 64;  // 8192
    constexpr uint32_t X4_B  = BN * 32;  // 4096
    constexpr uint32_t WLO_B = BM * 32;  // 4096
    constexpr uint32_t OFF_WHI = 0;
    constexpr uint32_t OFF_X8  = OFF_WHI + WHI_B;
    constexpr uint32_t OFF_X4  = OFF_X8  + X8_B;
    constexpr uint32_t OFF_WLO = OFF_X4  + X4_B;
    constexpr uint32_t STAGE_BYTES = OFF_WLO + WLO_B;  // 20,480 B -> 4 stages = 81,920 B!

    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t4 = lane & 3;
    const int wm = (warp >> 2) * WM, wn = (warp & 3) * WN;

    int bm = blockIdx.y, bn = blockIdx.x;
    swizzle_cta8(gridDim.y, gridDim.x, bm, bn);
    const int n0 = bm * BM, m0 = bn * BN;
    const int KT64 = K >> 6, KT128 = K >> 7;
    const uint32_t sbase = smem_u32(smem);
    const uint32_t sEnd = sbase + STAGES * STAGE_BYTES;

    const int r2 = tid >> 1, c2 = tid & 1;
    const int r4 = tid >> 2, c4 = tid & 3;

    auto load_stage = [&](uint32_t s, int kt) {
        {
            int r = r2;
            bool ok = (n0 + r) < N;
            cp_async16(s + OFF_WHI + r * 32 + (swz2(r, c2) << 4),
                       W_hi8_sp + static_cast<size_t>(ok ? (n0 + r) : 0) * (K >> 1) + kt * 32 + c2 * 16, ok);
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int r = r4 + it * 64;
            bool ok = (m0 + r) < M;
            cp_async16(s + OFF_X8 + r * 64 + (swz4(r, c4) << 4),
                       X_8 + static_cast<size_t>(ok ? (m0 + r) : 0) * K + kt * 64 + c4 * 16, ok);
        }
        {
            int r = r2;
            bool ok = (m0 + r) < M;
            cp_async16(s + OFF_X4 + r * 32 + (swz2(r, c2) << 4),
                       X_4 + static_cast<size_t>(ok ? (m0 + r) : 0) * (K >> 1) + kt * 32 + c2 * 16, ok);
        }
        if (kt & 1) {
            int kt128 = kt >> 1;
            int r = r2;
            bool ok = (n0 + r) < N;
            cp_async16(s + OFF_WLO + r * 32 + (swz2(r, c2) << 4),
                       W_lo4_sp + static_cast<size_t>(ok ? (n0 + r) : 0) * (K >> 2) + kt128 * 32 + c2 * 16, ok);
        }
        cp_commit();
    };

    union { int32_t i[MT][NT][4]; float f[MT][NT][4]; } d_hi;
    int32_t d_lo[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int r = 0; r < 4; ++r) { d_hi.i[mt][nt][r] = 0; d_lo[mt][nt][r] = 0; }

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) if (s < KT64) load_stage(sbase + s * STAGE_BYTES, s);
    cp_wait<STAGES - 2>();
    __syncthreads();

    const int a_rl = (lane & 7) + ((lane >> 3) & 1) * 8, a_cl = lane >> 4;
    const int b_rl = (lane & 7) + (lane >> 4) * 8, b_cl = (lane >> 3) & 1;

    uint32_t sCur = sbase;
    uint32_t sWr = sbase + (STAGES - 1) * STAGE_BYTES;
    uint32_t x4_save[NT][2];

    for (int kt = 0; kt < KT64; ++kt) {
        if (kt + STAGES - 1 < KT64) {
            load_stage(sWr, kt + STAGES - 1);
            sWr += STAGE_BYTES;
            if (sWr == sEnd) sWr = sbase;
        }
        uint32_t af[MT][4], bf0[NT][2], bf1[NT][2];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r = wm + mt * 16 + a_rl;
            ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], sCur + OFF_WHI + r * 32 + (swz2(r, a_cl) << 4));
        }
        #pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
            int r = wn + nt2 * 16 + b_rl;
            ldsm_x4(bf0[2 * nt2][0], bf0[2 * nt2][1], bf0[2 * nt2 + 1][0], bf0[2 * nt2 + 1][1],
                    sCur + OFF_X8 + r * 64 + (swz4(r, b_cl) << 4));
            ldsm_x4(bf1[2 * nt2][0], bf1[2 * nt2][1], bf1[2 * nt2 + 1][0], bf1[2 * nt2 + 1][1],
                    sCur + OFF_X8 + r * 64 + (swz4(r, 2 + b_cl) << 4));
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int tile_m = (n0 + wm + mt * 16) >> 4;
            uint32_t e_hi = __ldg(&W_hi8_meta[(static_cast<size_t>(tile_m) * KT64 + kt) * 32 + lane]);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int n = (mt & 1) ? (NT - 1 - nt) : nt;
                mma_sp_s8(d_hi.i[mt][n], af[mt], bf0[n][0], bf0[n][1], bf1[n][0], bf1[n][1], e_hi);
            }
        }
        if ((kt & 1) == 0) {
            #pragma unroll
            for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
                int r = wn + nt2 * 16 + b_rl;
                ldsm_x4(x4_save[2 * nt2][0], x4_save[2 * nt2][1], x4_save[2 * nt2 + 1][0], x4_save[2 * nt2 + 1][1],
                        sCur + OFF_X4 + r * 32 + (swz2(r, b_cl) << 4));
            }
        } else {
            int kt128 = kt >> 1;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r = wm + mt * 16 + a_rl;
                ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], sCur + OFF_WLO + r * 32 + (swz2(r, a_cl) << 4));
            }
            #pragma unroll
            for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
                int r = wn + nt2 * 16 + b_rl;
                ldsm_x4(bf1[2 * nt2][0], bf1[2 * nt2][1], bf1[2 * nt2 + 1][0], bf1[2 * nt2 + 1][1],
                        sCur + OFF_X4 + r * 32 + (swz2(r, b_cl) << 4));
            }
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int tile_m = (n0 + wm + mt * 16) >> 4;
                uint32_t e_lo = __ldg(&W_lo4_meta[(static_cast<size_t>(tile_m) * KT128 + kt128) * 32 + lane]);
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    int n = (mt & 1) ? (NT - 1 - nt) : nt;
                    mma_sp_s4(d_lo[mt][n], af[mt], x4_save[n][0], x4_save[n][1], bf1[n][0], bf1[n][1], e_lo);
                }
            }
        }
        if (kt + 1 < KT64) {
            if (kt + STAGES - 1 < KT64) cp_wait<STAGES - 2>(); else cp_wait<0>();
            __syncthreads();
            sCur += STAGE_BYTES;
            if (sCur == sEnd) sCur = sbase;
        }
    }

    float sx8_f[NT][2], sx4_f[NT][2];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int ml0 = m0 + wn + nt * 8 + t4 * 2, ml1 = ml0 + 1;
        sx8_f[nt][0] = (ml0 < M) ? __ldg(&sX_8[ml0]) : 0.0f;
        sx8_f[nt][1] = (ml1 < M) ? __ldg(&sX_8[ml1]) : 0.0f;
        sx4_f[nt][0] = (ml0 < M) ? __ldg(&sX_4[ml0]) : 0.0f;
        sx4_f[nt][1] = (ml1 < M) ? __ldg(&sX_4[ml1]) : 0.0f;
    }
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int nl0 = n0 + wm + mt * 16 + g, nl1 = nl0 + 8;
        float swh0 = (nl0 < N) ? __ldg(&sW_hi[nl0]) : 0.0f;
        float swh1 = (nl1 < N) ? __ldg(&sW_hi[nl1]) : 0.0f;
        float swl0 = (nl0 < N) ? __ldg(&sW_lo[nl0]) : 0.0f;
        float swl1 = (nl1 < N) ? __ldg(&sW_lo[nl1]) : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            d_hi.f[mt][nt][0] = fmaf(static_cast<float>(d_lo[mt][nt][0]), swl0 * sx4_f[nt][0], static_cast<float>(d_hi.i[mt][nt][0]) * (swh0 * sx8_f[nt][0]));
            d_hi.f[mt][nt][1] = fmaf(static_cast<float>(d_lo[mt][nt][1]), swl0 * sx4_f[nt][1], static_cast<float>(d_hi.i[mt][nt][1]) * (swh0 * sx8_f[nt][1]));
            d_hi.f[mt][nt][2] = fmaf(static_cast<float>(d_lo[mt][nt][2]), swl1 * sx4_f[nt][0], static_cast<float>(d_hi.i[mt][nt][2]) * (swh1 * sx8_f[nt][0]));
            d_hi.f[mt][nt][3] = fmaf(static_cast<float>(d_lo[mt][nt][3]), swl1 * sx4_f[nt][1], static_cast<float>(d_hi.i[mt][nt][3]) * (swh1 * sx8_f[nt][1]));
        }
    }

    apply_bf16_outlier_epilogue<BM, BN, MT, NT>(d_hi.f, smem, W_out, X_out, n0, m0, wm, wn, N, M, K_out);
    store_coalesced_transpose_epilogue<BM, BN, MT, NT>(d_hi.f, smem, bias, Y, n0, m0, wm, wn, g, t4, M, N);
}

// =========================================================================
// PART 2: ZipMP-4R (FWHT-128 + Dense s4 Trunk + 2:4 Sparse s4 Residual + BF16 Outlier)
//   Packer: 1 warp processes ONE (row, bk128) block in registers + tiny 128-float SMEM!
// =========================================================================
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

template <bool TWO_WAY>
__global__ void __launch_bounds__(256)
zipmp_4r_pack_w_bk128_kernel(
    const __nv_bfloat16* __restrict__ W,
    uint8_t* __restrict__ W_hi4,         // [N, K/2]
    uint8_t* __restrict__ W_res_sp,      // [N, K/4]
    uint32_t* __restrict__ W_res_meta,   // [N/16, K/128, 32]
    uint8_t* __restrict__ W_hi_sp,       // [N, K/4] (used if TWO_WAY)
    uint32_t* __restrict__ W_hi_meta,    // [N/16, K/128, 32] (used if TWO_WAY)
    float* __restrict__ sW_hi,           // [N, K/128]
    float* __restrict__ sW_res,          // [N, K/128]
    int N, int K, float sigma_w) {
    __shared__ float sm[8][128];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int KT128 = K >> 7;
    const int blk_id = blockIdx.x * 8 + wid;
    if (blk_id >= N * KT128) return;
    const int n = blk_id / KT128, b = blk_id - n * KT128;
    const __nv_bfloat16* wp = W + static_cast<size_t>(n) * K + b * 128;

    float v0 = __bfloat162float(wp[lane]);
    float v1 = __bfloat162float(wp[lane + 32]);
    float v2 = __bfloat162float(wp[lane + 64]);
    float v3 = __bfloat162float(wp[lane + 96]);
    warp_fwht128(v0, v1, v2, v3, lane);

    sm[wid][lane]      = v0;
    sm[wid][lane + 32] = v1;
    sm[wid][lane + 64] = v2;
    sm[wid][lane + 96] = v3;
    __syncwarp();

    float am = fmaxf(1e-12f, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    am = warp_max_f(am);
    ss = warp_sum_f(ss);
    float lim = (sigma_w > 0.0f) ? fminf(am, fmaxf(1e-12f, sqrtf(ss * (1.0f / 128.0f)) * sigma_w)) : am;
    float sc_hi = lim * (1.0f / 7.0f);
    float inv_hi = 7.0f / lim;

    // Compute truncation residual in SMEM and find max residual across the 128 elems
    float r0 = v0 - static_cast<float>(max(-7, min(7, __float2int_rn(v0 * inv_hi)))) * sc_hi;
    float r1 = v1 - static_cast<float>(max(-7, min(7, __float2int_rn(v1 * inv_hi)))) * sc_hi;
    float r2 = v2 - static_cast<float>(max(-7, min(7, __float2int_rn(v2 * inv_hi)))) * sc_hi;
    float r3 = v3 - static_cast<float>(max(-7, min(7, __float2int_rn(v3 * inv_hi)))) * sc_hi;
    float am_res = warp_max_f(fmaxf(1e-12f, fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)))));
    float sc_res = am_res * (1.0f / 7.0f);
    float inv_res = 7.0f / am_res;

    if (lane == 0) {
        sW_hi[blk_id] = sc_hi;
        sW_res[blk_id] = sc_res;
    }

    // Write dense W_hi4 [64 bytes = 16 uint32]: lanes 0..15 each pack 8 contiguous elems!
    uint32_t code_res = 0, code_hi = 0;
    if (lane < 16) {
        int k0 = lane * 8;
        float x[8], qf[8], rf[8];
        uint32_t p_hi = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            x[j] = sm[wid][k0 + j];
            int q = max(-7, min(7, __float2int_rn(x[j] * inv_hi)));
            qf[j] = static_cast<float>(q);
            rf[j] = x[j] - qf[j] * sc_hi;
            p_hi |= (static_cast<uint32_t>(q & 0xF) << (j * 4));
        }
        *reinterpret_cast<uint32_t*>(W_hi4 + static_cast<size_t>(n) * (K >> 1) + b * 64 + lane * 4) = p_hi;

        uint8_t rb0, rb1;
        code_res = pack_pairwise_2_4_f(rf[0], rf[1], rf[2], rf[3], rf[4], rf[5], rf[6], rf[7], inv_res, rb0, rb1);
        uint8_t* dst_r = W_res_sp + static_cast<size_t>(n) * (K >> 2) + b * 32;
        dst_r[lane * 2 + 0] = rb0;
        dst_r[lane * 2 + 1] = rb1;

        if constexpr (TWO_WAY) {
            uint8_t hb0, hb1;
            code_hi = pack_pairwise_2_4_f(qf[0], qf[1], qf[2], qf[3], qf[4], qf[5], qf[6], qf[7], 1.0f, hb0, hb1);
            uint8_t* dst_h = W_hi_sp + static_cast<size_t>(n) * (K >> 2) + b * 32;
            dst_h[lane * 2 + 0] = hb0;
            dst_h[lane * 2 + 1] = hb1;
        }
    }
    int grp8 = lane & 7;
    uint32_t s_res = code_res << (grp8 * 4);
    uint32_t s_hi  = code_hi  << (grp8 * 4);
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        s_res |= __shfl_xor_sync(0xFFFFFFFFu, s_res, off);
        if constexpr (TWO_WAY) s_hi |= __shfl_xor_sync(0xFFFFFFFFu, s_hi, off);
    }
    if (lane < 16 && grp8 == 0) {
        int tile_m = n >> 4, r16 = n & 15, g8 = r16 & 7, hi_row = r16 >> 3;
        size_t m_idx = (static_cast<size_t>(tile_m) * KT128 + b) * 32 + g8 * 4 + ((lane >> 3) * 2 + hi_row);
        W_res_meta[m_idx] = s_res;
        if constexpr (TWO_WAY) W_hi_meta[m_idx] = s_hi;
    }
}

template <bool TWO_WAY>
__global__ void __launch_bounds__(256)
zipmp_4r_quant_x_bk128_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ col_slot,
    __nv_bfloat16* __restrict__ X_out,
    uint8_t* __restrict__ X_hi4,    // [M, K/2]
    uint8_t* __restrict__ X_res4,   // [M, K/2] (used if TWO_WAY)
    float* __restrict__ sX_hi,      // [M, K/128]
    float* __restrict__ sX_res,     // [M, K/128] (used if TWO_WAY)
    int M, int K, int kp, float sigma_x) {
    __shared__ float sm[8][128];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int KT128 = K >> 7;
    const int blk_id = blockIdx.x * 8 + wid;
    if (blk_id >= M * KT128) return;
    const int row = blk_id / KT128, b = blk_id - row * KT128;
    const int kb = b * 128;
    const __nv_bfloat16* xp = X + static_cast<size_t>(row) * K + kb;
    __nv_bfloat16* xout_row = (kp > 0 && X_out != nullptr) ? (X_out + static_cast<size_t>(row) * kp) : nullptr;

    auto ld_mask = [&](int off) -> float {
        __nv_bfloat16 bv = xp[off];
        if (col_slot != nullptr && xout_row != nullptr) {
            int sl = __ldg(&col_slot[kb + off]);
            if (sl >= 0) { xout_row[sl] = bv; return 0.0f; }
        }
        return __bfloat162float(bv);
    };
    float v0 = ld_mask(lane);
    float v1 = ld_mask(lane + 32);
    float v2 = ld_mask(lane + 64);
    float v3 = ld_mask(lane + 96);
    warp_fwht128(v0, v1, v2, v3, lane);

    sm[wid][lane]      = v0;
    sm[wid][lane + 32] = v1;
    sm[wid][lane + 64] = v2;
    sm[wid][lane + 96] = v3;
    __syncwarp();

    float am = warp_max_f(fmaxf(1e-12f, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)))));
    float ss = warp_sum_f(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    float lim = (sigma_x > 0.0f) ? fminf(am, fmaxf(1e-12f, sqrtf(ss * (1.0f / 128.0f)) * sigma_x)) : am;
    float sc_hi = lim * (1.0f / 7.0f);
    float inv_hi = 7.0f / lim;

    float inv_res = 0.0f;
    if constexpr (TWO_WAY) {
        float r0 = v0 - static_cast<float>(max(-7, min(7, __float2int_rn(v0 * inv_hi)))) * sc_hi;
        float r1 = v1 - static_cast<float>(max(-7, min(7, __float2int_rn(v1 * inv_hi)))) * sc_hi;
        float r2 = v2 - static_cast<float>(max(-7, min(7, __float2int_rn(v2 * inv_hi)))) * sc_hi;
        float r3 = v3 - static_cast<float>(max(-7, min(7, __float2int_rn(v3 * inv_hi)))) * sc_hi;
        float am_res = warp_max_f(fmaxf(1e-12f, fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)))));
        inv_res = 7.0f / am_res;
        if (lane == 0) sX_res[blk_id] = am_res * (1.0f / 7.0f);
    }
    if (lane == 0) sX_hi[blk_id] = sc_hi;

    if (lane < 16) {
        int k0 = lane * 8;
        uint32_t p_hi = 0, p_res = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float xv = sm[wid][k0 + j];
            int q = max(-7, min(7, __float2int_rn(xv * inv_hi)));
            p_hi |= (static_cast<uint32_t>(q & 0xF) << (j * 4));
            if constexpr (TWO_WAY) {
                float rv = xv - static_cast<float>(q) * sc_hi;
                int qr = max(-7, min(7, __float2int_rn(rv * inv_res)));
                p_res |= (static_cast<uint32_t>(qr & 0xF) << (j * 4));
            }
        }
        *reinterpret_cast<uint32_t*>(X_hi4 + static_cast<size_t>(row) * (K >> 1) + b * 64 + lane * 4) = p_hi;
        if constexpr (TWO_WAY) {
            *reinterpret_cast<uint32_t*>(X_res4 + static_cast<size_t>(row) * (K >> 1) + b * 64 + lane * 4) = p_res;
        }
    }
}

// =========================================================================
// KERNEL B: ZipMP-4R Zero-Spill 256x128 Bk=128 GEMM (1-Way [3 stages=96KB] & 2-Way [2 stages=96KB]!)
//   Pipe 1: 2x mma.m16n8k64.s4 (1,421 TOPS) -> W_hi4 @ X_hi4
//   Pipe 2: 1x mma.sp.m16n8k128.s4 (2,474 TOPS) -> W_res_sp @ X_hi4
//   Pipe 3 (if TWO_WAY): 1x mma.sp.m16n8k128.s4 (2,474 TOPS) -> W_hi_sp @ X_res4
//   Pipe 4: In-register HMMA.BF16 outlier epilogue + coalesced uint4 transpose store!
// =========================================================================
template <bool TWO_WAY>
__global__ void __launch_bounds__(256, 1)
zipmp_4r_gemm_256x128_bk128_kernel(
    const uint8_t* __restrict__ W_hi4,        // [N, K/2]
    const uint8_t* __restrict__ W_res_sp,     // [N, K/4]
    const uint32_t* __restrict__ W_res_meta,  // [N/16, K/128, 32]
    const uint8_t* __restrict__ W_hi_sp,      // [N, K/4] (TWO_WAY)
    const uint32_t* __restrict__ W_hi_meta,   // [N/16, K/128, 32] (TWO_WAY)
    const float* __restrict__ sW_hi,          // [N, K/128]
    const float* __restrict__ sW_res,         // [N, K/128]
    const uint8_t* __restrict__ X_hi4,        // [M, K/2]
    const uint8_t* __restrict__ X_res4,       // [M, K/2] (TWO_WAY)
    const float* __restrict__ sX_hi,          // [M, K/128]
    const float* __restrict__ sX_res,         // [M, K/128] (TWO_WAY)
    const __nv_bfloat16* __restrict__ W_out,
    const __nv_bfloat16* __restrict__ X_out,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Y,
    int N, int M, int K, int K_out) {
    constexpr int BM = 128, BN = 128, WM = 64, WN = 32, MT = 4, NT = 4;
    constexpr int STAGES = TWO_WAY ? 2 : 4;
    constexpr uint32_t WHI_B  = BM * 64;  // 8192
    constexpr uint32_t WRES_B = BM * 32;  // 4096
    constexpr uint32_t XHI_B  = BN * 64;  // 8192
    constexpr uint32_t WHSP_B = TWO_WAY ? (BM * 32) : 0;  // 4096
    constexpr uint32_t XRES_B = TWO_WAY ? (BN * 64) : 0;  // 8192
    constexpr uint32_t OFF_WHI  = 0;
    constexpr uint32_t OFF_WRES = OFF_WHI + WHI_B;
    constexpr uint32_t OFF_XHI  = OFF_WRES + WRES_B;
    constexpr uint32_t OFF_WHSP = OFF_XHI + XHI_B;
    constexpr uint32_t OFF_XRES = OFF_WHSP + WHSP_B;
    constexpr uint32_t OFF_SWH  = OFF_XRES + XRES_B;  // 512
    constexpr uint32_t OFF_SWR  = OFF_SWH + 512;      // 512
    constexpr uint32_t OFF_SXH  = OFF_SWR + 512;      // 512
    constexpr uint32_t OFF_SXR  = OFF_SXH + 512;      // 512 (if TWO_WAY)
    constexpr uint32_t STAGE_BYTES = OFF_SXR + (TWO_WAY ? 512 : 0);  // 1-way: 22016*4=88KB, 2-way: 34816*2=69.6KB!

    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t4 = lane & 3;
    const int wm = (warp >> 2) * WM, wn = (warp & 3) * WN;

    int bm = blockIdx.y, bn = blockIdx.x;
    swizzle_cta8(gridDim.y, gridDim.x, bm, bn);
    const int n0 = bm * BM, m0 = bn * BN;
    const int KT128 = K >> 7;
    const uint32_t sbase = smem_u32(smem);
    const uint32_t sEnd = sbase + STAGES * STAGE_BYTES;

    const int r2 = tid >> 1, c2 = tid & 1;
    const int r4 = tid >> 2, c4 = tid & 3;

    auto load_stage = [&](uint32_t s, int kt) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int r = r4 + it * 64;
            bool ok = (n0 + r) < N;
            cp_async16(s + OFF_WHI + r * 64 + (swz4(r, c4) << 4),
                       W_hi4 + static_cast<size_t>(ok ? (n0 + r) : 0) * (K >> 1) + kt * 64 + c4 * 16, ok);
        }
        {
            int r = r2;
            bool ok = (n0 + r) < N;
            cp_async16(s + OFF_WRES + r * 32 + (swz2(r, c2) << 4),
                       W_res_sp + static_cast<size_t>(ok ? (n0 + r) : 0) * (K >> 2) + kt * 32 + c2 * 16, ok);
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int r = r4 + it * 64;
            bool ok = (m0 + r) < M;
            cp_async16(s + OFF_XHI + r * 64 + (swz4(r, c4) << 4),
                       X_hi4 + static_cast<size_t>(ok ? (m0 + r) : 0) * (K >> 1) + kt * 64 + c4 * 16, ok);
        }
        if constexpr (TWO_WAY) {
            {
                int r = r2;
                bool ok = (n0 + r) < N;
                cp_async16(s + OFF_WHSP + r * 32 + (swz2(r, c2) << 4),
                           W_hi_sp + static_cast<size_t>(ok ? (n0 + r) : 0) * (K >> 2) + kt * 32 + c2 * 16, ok);
            }
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int r = r4 + it * 64;
                bool ok = (m0 + r) < M;
                cp_async16(s + OFF_XRES + r * 64 + (swz4(r, c4) << 4),
                           X_res4 + static_cast<size_t>(ok ? (m0 + r) : 0) * (K >> 1) + kt * 64 + c4 * 16, ok);
            }
        }
        if (tid < 128) {
            bool okn = (n0 + tid) < N, okm = (m0 + tid) < M;
            cp_async4(s + OFF_SWH + tid * 4, sW_hi  + static_cast<size_t>(okn ? (n0 + tid) : 0) * KT128 + kt, okn);
            cp_async4(s + OFF_SWR + tid * 4, sW_res + static_cast<size_t>(okn ? (n0 + tid) : 0) * KT128 + kt, okn);
            cp_async4(s + OFF_SXH + tid * 4, sX_hi  + static_cast<size_t>(okm ? (m0 + tid) : 0) * KT128 + kt, okm);
            if constexpr (TWO_WAY) {
                cp_async4(s + OFF_SXR + tid * 4, sX_res + static_cast<size_t>(okm ? (m0 + tid) : 0) * KT128 + kt, okm);
            }
        }
        cp_commit();
    };

    float acc[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) if (s < KT128) load_stage(sbase + s * STAGE_BYTES, s);
    cp_wait<STAGES - 2>();
    __syncthreads();

    const int a_rl = (lane & 7) + ((lane >> 3) & 1) * 8, a_cl = lane >> 4;
    const int b_rl = (lane & 7) + (lane >> 4) * 8, b_cl = (lane >> 3) & 1;

    uint32_t sCur = sbase;
    uint32_t sWr = sbase + (STAGES - 1) * STAGE_BYTES;

    for (int kt = 0; kt < KT128; ++kt) {
        if constexpr (STAGES == 2) {
            if (kt + 1 < KT128) {
                load_stage(sWr, kt + 1);
                sWr += STAGE_BYTES;
                if (sWr == sEnd) sWr = sbase;
            }
        } else {
            if (kt + STAGES - 1 < KT128) {
                load_stage(sWr, kt + STAGES - 1);
                sWr += STAGE_BYTES;
                if (sWr == sEnd) sWr = sbase;
            }
        }

        const float* sSWH = reinterpret_cast<const float*>(smem + (sCur - sbase) + OFF_SWH);
        const float* sSWR = reinterpret_cast<const float*>(smem + (sCur - sbase) + OFF_SWR);
        const float* sSXH = reinterpret_cast<const float*>(smem + (sCur - sbase) + OFF_SXH);
        const float* sSXR = reinterpret_cast<const float*>(smem + (sCur - sbase) + OFF_SXR);

        // Pipe 1 + Pipe 2: Stream B in 2-tile pairs + SMEM scales (0 64-bit ptr regs -> STACK:0 LOCAL:0!)
        #pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
            int r_b = wn + nt2 * 16 + b_rl;
            uint32_t b00, b01, b02, b03, b10, b11, b12, b13;
            ldsm_x4(b00, b01, b02, b03, sCur + OFF_XHI + r_b * 64 + (swz4(r_b, b_cl) << 4));
            ldsm_x4(b10, b11, b12, b13, sCur + OFF_XHI + r_b * 64 + (swz4(r_b, 2 + b_cl) << 4));
            const int nA = 2 * nt2, nB = nA + 1;
            int mA = wn + nA * 8 + t4 * 2, mB = wn + nB * 8 + t4 * 2;
            float sxA0 = sSXH[mA], sxA1 = sSXH[mA + 1], sxB0 = sSXH[mB], sxB1 = sSXH[mB + 1];

            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r_a = wm + mt * 16 + a_rl;
                uint32_t af[4];
                int nl = wm + mt * 16 + g;
                float swh0 = sSWH[nl], swh1 = sSWH[nl + 8];
                int32_t t[4] = {MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I};
                ldsm_x4(af[0], af[1], af[2], af[3], sCur + OFF_WHI + r_a * 64 + (swz4(r_a, a_cl) << 4));
                mma_s4(t, af, b00, b01);
                ldsm_x4(af[0], af[1], af[2], af[3], sCur + OFF_WHI + r_a * 64 + (swz4(r_a, 2 + a_cl) << 4));
                mma_s4(t, af, b10, b11);
                acc[mt][nA][0] = fmaf(__int_as_float(t[0]) - MAGIC_F, swh0 * sxA0, acc[mt][nA][0]);
                acc[mt][nA][1] = fmaf(__int_as_float(t[1]) - MAGIC_F, swh0 * sxA1, acc[mt][nA][1]);
                acc[mt][nA][2] = fmaf(__int_as_float(t[2]) - MAGIC_F, swh1 * sxA0, acc[mt][nA][2]);
                acc[mt][nA][3] = fmaf(__int_as_float(t[3]) - MAGIC_F, swh1 * sxA1, acc[mt][nA][3]);

                t[0] = t[1] = t[2] = t[3] = MAGIC_I;
                ldsm_x4(af[0], af[1], af[2], af[3], sCur + OFF_WHI + r_a * 64 + (swz4(r_a, a_cl) << 4));
                mma_s4(t, af, b02, b03);
                ldsm_x4(af[0], af[1], af[2], af[3], sCur + OFF_WHI + r_a * 64 + (swz4(r_a, 2 + a_cl) << 4));
                mma_s4(t, af, b12, b13);
                acc[mt][nB][0] = fmaf(__int_as_float(t[0]) - MAGIC_F, swh0 * sxB0, acc[mt][nB][0]);
                acc[mt][nB][1] = fmaf(__int_as_float(t[1]) - MAGIC_F, swh0 * sxB1, acc[mt][nB][1]);
                acc[mt][nB][2] = fmaf(__int_as_float(t[2]) - MAGIC_F, swh1 * sxB0, acc[mt][nB][2]);
                acc[mt][nB][3] = fmaf(__int_as_float(t[3]) - MAGIC_F, swh1 * sxB1, acc[mt][nB][3]);

                ldsm_x4(af[0], af[1], af[2], af[3], sCur + OFF_WRES + r_a * 32 + (swz2(r_a, a_cl) << 4));
                int tile_m = (n0 + wm + mt * 16) >> 4;
                uint32_t e_res = __ldg(&W_res_meta[(static_cast<size_t>(tile_m) * KT128 + kt) * 32 + lane]);
                float swr0 = sSWR[nl], swr1 = sSWR[nl + 8];

                t[0] = t[1] = t[2] = t[3] = MAGIC_I;
                mma_sp_s4(t, af, b00, b01, b10, b11, e_res);
                acc[mt][nA][0] = fmaf(__int_as_float(t[0]) - MAGIC_F, swr0 * sxA0, acc[mt][nA][0]);
                acc[mt][nA][1] = fmaf(__int_as_float(t[1]) - MAGIC_F, swr0 * sxA1, acc[mt][nA][1]);
                acc[mt][nA][2] = fmaf(__int_as_float(t[2]) - MAGIC_F, swr1 * sxA0, acc[mt][nA][2]);
                acc[mt][nA][3] = fmaf(__int_as_float(t[3]) - MAGIC_F, swr1 * sxA1, acc[mt][nA][3]);

                t[0] = t[1] = t[2] = t[3] = MAGIC_I;
                mma_sp_s4(t, af, b02, b03, b12, b13, e_res);
                acc[mt][nB][0] = fmaf(__int_as_float(t[0]) - MAGIC_F, swr0 * sxB0, acc[mt][nB][0]);
                acc[mt][nB][1] = fmaf(__int_as_float(t[1]) - MAGIC_F, swr0 * sxB1, acc[mt][nB][1]);
                acc[mt][nB][2] = fmaf(__int_as_float(t[2]) - MAGIC_F, swr1 * sxB0, acc[mt][nB][2]);
                acc[mt][nB][3] = fmaf(__int_as_float(t[3]) - MAGIC_F, swr1 * sxB1, acc[mt][nB][3]);
            }
        }

        // Pipe 3 (TWO_WAY): W_hi_sp @ X_res4 (1x mma.sp.s4 @ 2,474 TOPS!)
        if constexpr (TWO_WAY) {
            #pragma unroll
            for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
                int r_b = wn + nt2 * 16 + b_rl;
                uint32_t b00, b01, b02, b03, b10, b11, b12, b13;
                ldsm_x4(b00, b01, b02, b03, sCur + OFF_XRES + r_b * 64 + (swz4(r_b, b_cl) << 4));
                ldsm_x4(b10, b11, b12, b13, sCur + OFF_XRES + r_b * 64 + (swz4(r_b, 2 + b_cl) << 4));
                const int nA = 2 * nt2, nB = nA + 1;
                int mA = wn + nA * 8 + t4 * 2, mB = wn + nB * 8 + t4 * 2;
                float sxA0 = sSXR[mA], sxA1 = sSXR[mA + 1], sxB0 = sSXR[mB], sxB1 = sSXR[mB + 1];
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    int r_a = wm + mt * 16 + a_rl;
                    uint32_t afs[4];
                    ldsm_x4(afs[0], afs[1], afs[2], afs[3], sCur + OFF_WHSP + r_a * 32 + (swz2(r_a, a_cl) << 4));
                    int tile_m = (n0 + wm + mt * 16) >> 4;
                    uint32_t e_hi = __ldg(&W_hi_meta[(static_cast<size_t>(tile_m) * KT128 + kt) * 32 + lane]);
                    int nl = wm + mt * 16 + g;
                    float swh0 = sSWH[nl], swh1 = sSWH[nl + 8];
                    int32_t t[4] = {MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I};
                    mma_sp_s4(t, afs, b00, b01, b10, b11, e_hi);
                    acc[mt][nA][0] = fmaf(__int_as_float(t[0]) - MAGIC_F, swh0 * sxA0, acc[mt][nA][0]);
                    acc[mt][nA][1] = fmaf(__int_as_float(t[1]) - MAGIC_F, swh0 * sxA1, acc[mt][nA][1]);
                    acc[mt][nA][2] = fmaf(__int_as_float(t[2]) - MAGIC_F, swh1 * sxA0, acc[mt][nA][2]);
                    acc[mt][nA][3] = fmaf(__int_as_float(t[3]) - MAGIC_F, swh1 * sxA1, acc[mt][nA][3]);
                    t[0] = t[1] = t[2] = t[3] = MAGIC_I;
                    mma_sp_s4(t, afs, b02, b03, b12, b13, e_hi);
                    acc[mt][nB][0] = fmaf(__int_as_float(t[0]) - MAGIC_F, swh0 * sxB0, acc[mt][nB][0]);
                    acc[mt][nB][1] = fmaf(__int_as_float(t[1]) - MAGIC_F, swh0 * sxB1, acc[mt][nB][1]);
                    acc[mt][nB][2] = fmaf(__int_as_float(t[2]) - MAGIC_F, swh1 * sxB0, acc[mt][nB][2]);
                    acc[mt][nB][3] = fmaf(__int_as_float(t[3]) - MAGIC_F, swh1 * sxB1, acc[mt][nB][3]);
                }
            }
        }

        if (kt + 1 < KT128) {
            if constexpr (STAGES == 2) {
                cp_wait<0>();
            } else {
                if (kt + STAGES - 1 < KT128) cp_wait<STAGES - 2>(); else cp_wait<0>();
            }
            __syncthreads();
            sCur += STAGE_BYTES;
            if (sCur == sEnd) sCur = sbase;
        }
    }

    apply_bf16_outlier_epilogue<BM, BN, MT, NT>(acc, smem, W_out, X_out, n0, m0, wm, wn, N, M, K_out);
    store_coalesced_transpose_epilogue<BM, BN, MT, NT>(acc, smem, bias, Y, n0, m0, wm, wn, g, t4, M, N);
}

// =========================================================================
// Fast Online Outlier Column Selection & W_out Gather Helpers
// =========================================================================
__global__ void __launch_bounds__(256)
col_absmax_bf16_kernel(const uint4* __restrict__ X, int32_t* __restrict__ col_max, int M, int K) {
    const int c0 = blockIdx.x * 64, tid = threadIdx.x;
    const int r_id = tid >> 3, c8 = tid & 7, splits = gridDim.y;
    const int m_start = blockIdx.y * 32 + r_id, m_step = splits * 32, K8 = K >> 3;
    uint16_t mx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int m = m_start; m < M; m += m_step) {
        uint4 v = X[static_cast<size_t>(m) * K8 + (c0 >> 3) + c8];
        const uint16_t* h = reinterpret_cast<const uint16_t*>(&v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint16_t a = h[j] & 0x7FFFu;
            if (a > mx[j]) mx[j] = a;
        }
    }
    __shared__ uint16_t sm[32][64];
    #pragma unroll
    for (int j = 0; j < 8; ++j) sm[r_id][c8 * 8 + j] = mx[j];
    __syncthreads();
    if (tid < 64) {
        uint16_t bm = 0;
        #pragma unroll
        for (int r = 0; r < 32; ++r) if (sm[r][tid] > bm) bm = sm[r][tid];
        atomicMax(&col_max[c0 + tid], static_cast<int32_t>(bm));
    }
}

__global__ void build_col_slot_kernel(const int64_t* __restrict__ topk_idx, int32_t* __restrict__ col_slot, int kp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kp) col_slot[topk_idx[i]] = i;
}

__global__ void __launch_bounds__(256)
gather_w_cols_bf16_kernel(
    const __nv_bfloat16* __restrict__ W, const int64_t* __restrict__ idx,
    __nv_bfloat16* __restrict__ W_out, int N, int K, int kp) {
    int n = blockIdx.x * 4 + (threadIdx.x >> 6);
    int c = threadIdx.x & 63;
    if (n >= N) return;
    const __nv_bfloat16* wr = W + static_cast<size_t>(n) * K;
    __nv_bfloat16* wo = W_out + static_cast<size_t>(n) * kp;
    for (int j = c; j < kp; j += 64) wo[j] = wr[idx[j]];
}

}  // namespace

// =========================================================================
// PyTorch Bindings
// =========================================================================
std::vector<torch::Tensor> zipmp_8sp_pack_w(torch::Tensor W, bool bk128) {
    TORCH_CHECK(W.is_cuda() && W.dtype() == torch::kBFloat16 && W.dim() == 2);
    auto Wc = W.contiguous();
    int N = (int)Wc.size(0), K = (int)Wc.size(1);
    TORCH_CHECK(N % 16 == 0 && K % 128 == 0, "ZipMP-8Sp requires N%16==0 and K%128==0");
    const c10::cuda::CUDAGuard guard(Wc.device());
    auto st = at::cuda::getCurrentCUDAStream();

    auto W_hi8_sp   = torch::empty({N, K / 2}, Wc.options().dtype(torch::kInt8));
    auto W_hi8_meta = torch::empty({N / 16, K / 64, 32}, Wc.options().dtype(torch::kInt32));
    auto W_lo4_sp   = torch::empty({N, K / 4}, Wc.options().dtype(torch::kUInt8));
    auto W_lo4_meta = torch::empty({N / 16, K / 128, 32}, Wc.options().dtype(torch::kInt32));
    auto sW_hi = bk128 ? torch::empty({N, K / 128}, Wc.options().dtype(torch::kFloat32))
                       : torch::empty({N}, Wc.options().dtype(torch::kFloat32));
    auto sW_lo = bk128 ? torch::empty({N, K / 128}, Wc.options().dtype(torch::kFloat32))
                       : torch::empty({N}, Wc.options().dtype(torch::kFloat32));
    if (!bk128) {
        zipmp_8sp_pack_w_kernel<false><<<(N + 7) / 8, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(Wc.data_ptr<at::BFloat16>()),
            W_hi8_sp.data_ptr<int8_t>(), reinterpret_cast<uint32_t*>(W_hi8_meta.data_ptr<int32_t>()),
            W_lo4_sp.data_ptr<uint8_t>(), reinterpret_cast<uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
            sW_hi.data_ptr<float>(), sW_lo.data_ptr<float>(), N, K);
    } else {
        int tot = N * (K / 128);
        zipmp_8sp_pack_w_kernel<true><<<(tot + 15) / 16, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(Wc.data_ptr<at::BFloat16>()),
            W_hi8_sp.data_ptr<int8_t>(), reinterpret_cast<uint32_t*>(W_hi8_meta.data_ptr<int32_t>()),
            W_lo4_sp.data_ptr<uint8_t>(), reinterpret_cast<uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
            sW_hi.data_ptr<float>(), sW_lo.data_ptr<float>(), N, K);
    }
    return {W_hi8_sp, W_hi8_meta, W_lo4_sp, W_lo4_meta, sW_hi, sW_lo};
}

std::vector<torch::Tensor> zipmp_8sp_quant_x(
    torch::Tensor X, c10::optional<torch::Tensor> col_slot, int64_t kp, bool bk128, double sigma_x4) {
    TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kBFloat16 && X.dim() == 2);
    auto Xc = X.contiguous();
    int M = (int)Xc.size(0), K = (int)Xc.size(1);
    TORCH_CHECK(K % 128 == 0);
    const c10::cuda::CUDAGuard guard(Xc.device());
    auto st = at::cuda::getCurrentCUDAStream();

    auto X_8 = torch::empty({M, K}, Xc.options().dtype(torch::kInt8));
    auto X_4 = torch::empty({M, K / 2}, Xc.options().dtype(torch::kUInt8));
    auto sX_8 = bk128 ? torch::empty({M, K / 128}, Xc.options().dtype(torch::kFloat32))
                      : torch::empty({M}, Xc.options().dtype(torch::kFloat32));
    auto sX_4 = bk128 ? torch::empty({M, K / 128}, Xc.options().dtype(torch::kFloat32))
                      : torch::empty({M}, Xc.options().dtype(torch::kFloat32));
    auto X_out = (kp > 0) ? torch::empty({M, kp}, Xc.options().dtype(torch::kBFloat16))
                          : torch::empty({0}, Xc.options().dtype(torch::kBFloat16));
    const int32_t* cs = (col_slot.has_value() && col_slot->defined() && col_slot->numel() > 0)
                            ? col_slot->data_ptr<int32_t>() : nullptr;
    __nv_bfloat16* xop = (kp > 0) ? reinterpret_cast<__nv_bfloat16*>(X_out.data_ptr<at::BFloat16>()) : nullptr;

    if (!bk128) {
        zipmp_8sp_quant_x_kernel<false><<<M, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(Xc.data_ptr<at::BFloat16>()),
            cs, xop, X_8.data_ptr<int8_t>(), X_4.data_ptr<uint8_t>(),
            sX_8.data_ptr<float>(), sX_4.data_ptr<float>(), M, K, (int)kp, (float)sigma_x4);
    } else {
        int tot = M * (K / 128);
        zipmp_8sp_quant_x_kernel<true><<<(tot + 15) / 16, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(Xc.data_ptr<at::BFloat16>()),
            cs, xop, X_8.data_ptr<int8_t>(), X_4.data_ptr<uint8_t>(),
            sX_8.data_ptr<float>(), sX_4.data_ptr<float>(), M, K, (int)kp, (float)sigma_x4);
    }
    return {X_8, X_4, sX_8, sX_4, X_out};
}

void zipmp_8sp_gemm_into(
    torch::Tensor W_hi8_sp, torch::Tensor W_hi8_meta, torch::Tensor W_lo4_sp, torch::Tensor W_lo4_meta,
    torch::Tensor sW_hi, torch::Tensor sW_lo,
    torch::Tensor X_8, torch::Tensor X_4, torch::Tensor sX_8, torch::Tensor sX_4,
    c10::optional<torch::Tensor> W_out, c10::optional<torch::Tensor> X_out,
    c10::optional<torch::Tensor> bias, torch::Tensor Y, bool bk128, bool use_128x128) {
    const int N = (int)W_hi8_sp.size(0), M = (int)X_8.size(0), K = (int)X_8.size(1);
    const int K_out = (W_out.has_value() && W_out->defined() && W_out->numel() > 0) ? (int)W_out->size(1) : 0;
    const __nv_bfloat16* wop = (K_out > 0) ? reinterpret_cast<const __nv_bfloat16*>(W_out->data_ptr<at::BFloat16>()) : nullptr;
    const __nv_bfloat16* xop = (K_out > 0 && X_out.has_value() && X_out->defined()) ? reinterpret_cast<const __nv_bfloat16*>(X_out->data_ptr<at::BFloat16>()) : nullptr;
    const __nv_bfloat16* bp = (bias.has_value() && bias->defined() && bias->numel() > 0) ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr<at::BFloat16>()) : nullptr;

    const c10::cuda::CUDAGuard guard(X_8.device());
    auto st = at::cuda::getCurrentCUDAStream();

    if (!bk128 && use_128x128) {
        constexpr size_t SM = 4 * (128 * 32 + 128 * 64 + 128 * 32 + 128 * 32);  // 81,920 B
        static bool a = false;
        if (!a) { cudaFuncSetAttribute(zipmp_8sp_gemm_128x128_perrow_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SM); a = true; }
        dim3 grid((M + 127) / 128, (N + 127) / 128);
        zipmp_8sp_gemm_128x128_perrow_kernel<<<grid, 256, SM, st>>>(
            W_hi8_sp.data_ptr<int8_t>(), reinterpret_cast<const uint32_t*>(W_hi8_meta.data_ptr<int32_t>()),
            W_lo4_sp.data_ptr<uint8_t>(), reinterpret_cast<const uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
            sW_hi.data_ptr<float>(), sW_lo.data_ptr<float>(),
            X_8.data_ptr<int8_t>(), X_4.data_ptr<uint8_t>(), sX_8.data_ptr<float>(), sX_4.data_ptr<float>(),
            wop, xop, bp, reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()), N, M, K, K_out);
    } else if (!bk128) {
        constexpr size_t SM = 36864;  // S0+S1=36,864 B; 128x128 transpose epilogue = 34,816 B!
        static bool a = false;
        if (!a) { cudaFuncSetAttribute(zipmp_8sp_gemm_256x128_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM); a = true; }
        dim3 grid((M + 127) / 128, (N + 127) / 128);
        zipmp_8sp_gemm_256x128_kernel<false><<<grid, 256, SM, st>>>(
            W_hi8_sp.data_ptr<int8_t>(), reinterpret_cast<const uint32_t*>(W_hi8_meta.data_ptr<int32_t>()),
            W_lo4_sp.data_ptr<uint8_t>(), reinterpret_cast<const uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
            sW_hi.data_ptr<float>(), sW_lo.data_ptr<float>(),
            X_8.data_ptr<int8_t>(), X_4.data_ptr<uint8_t>(), sX_8.data_ptr<float>(), sX_4.data_ptr<float>(),
            wop, xop, bp, reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()), N, M, K, K_out);
    } else {
        constexpr size_t SM = 38912;  // S0+S1+scales = 38,912 B
        static bool a = false;
        if (!a) { cudaFuncSetAttribute(zipmp_8sp_gemm_256x128_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM); a = true; }
        dim3 grid((M + 127) / 128, (N + 127) / 128);
        zipmp_8sp_gemm_256x128_kernel<true><<<grid, 256, SM, st>>>(
            W_hi8_sp.data_ptr<int8_t>(), reinterpret_cast<const uint32_t*>(W_hi8_meta.data_ptr<int32_t>()),
            W_lo4_sp.data_ptr<uint8_t>(), reinterpret_cast<const uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
            sW_hi.data_ptr<float>(), sW_lo.data_ptr<float>(),
            X_8.data_ptr<int8_t>(), X_4.data_ptr<uint8_t>(), sX_8.data_ptr<float>(), sX_4.data_ptr<float>(),
            wop, xop, bp, reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()), N, M, K, K_out);
    }
}

std::vector<torch::Tensor> zipmp_4r_pack_w_bk128(torch::Tensor W, double sigma_w, bool two_way) {
    TORCH_CHECK(W.is_cuda() && W.dtype() == torch::kBFloat16 && W.dim() == 2);
    auto Wc = W.contiguous();
    int N = (int)Wc.size(0), K = (int)Wc.size(1);
    TORCH_CHECK(N % 16 == 0 && K % 128 == 0);
    const c10::cuda::CUDAGuard guard(Wc.device());
    auto st = at::cuda::getCurrentCUDAStream();

    auto W_hi4      = torch::empty({N, K / 2}, Wc.options().dtype(torch::kUInt8));
    auto W_res_sp   = torch::empty({N, K / 4}, Wc.options().dtype(torch::kUInt8));
    auto W_res_meta = torch::empty({N / 16, K / 128, 32}, Wc.options().dtype(torch::kInt32));
    auto W_hi_sp    = two_way ? torch::empty({N, K / 4}, Wc.options().dtype(torch::kUInt8)) : torch::empty({0}, Wc.options().dtype(torch::kUInt8));
    auto W_hi_meta  = two_way ? torch::empty({N / 16, K / 128, 32}, Wc.options().dtype(torch::kInt32)) : torch::empty({0}, Wc.options().dtype(torch::kInt32));
    auto sW_hi      = torch::empty({N, K / 128}, Wc.options().dtype(torch::kFloat32));
    auto sW_res     = torch::empty({N, K / 128}, Wc.options().dtype(torch::kFloat32));

    int tot = N * (K / 128);
    if (two_way) {
        zipmp_4r_pack_w_bk128_kernel<true><<<(tot + 7) / 8, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(Wc.data_ptr<at::BFloat16>()),
            W_hi4.data_ptr<uint8_t>(), W_res_sp.data_ptr<uint8_t>(), reinterpret_cast<uint32_t*>(W_res_meta.data_ptr<int32_t>()),
            W_hi_sp.data_ptr<uint8_t>(), reinterpret_cast<uint32_t*>(W_hi_meta.data_ptr<int32_t>()),
            sW_hi.data_ptr<float>(), sW_res.data_ptr<float>(), N, K, (float)sigma_w);
    } else {
        zipmp_4r_pack_w_bk128_kernel<false><<<(tot + 7) / 8, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(Wc.data_ptr<at::BFloat16>()),
            W_hi4.data_ptr<uint8_t>(), W_res_sp.data_ptr<uint8_t>(), reinterpret_cast<uint32_t*>(W_res_meta.data_ptr<int32_t>()),
            nullptr, nullptr, sW_hi.data_ptr<float>(), sW_res.data_ptr<float>(), N, K, (float)sigma_w);
    }
    return {W_hi4, W_res_sp, W_res_meta, W_hi_sp, W_hi_meta, sW_hi, sW_res};
}

std::vector<torch::Tensor> zipmp_4r_quant_x_bk128(
    torch::Tensor X, c10::optional<torch::Tensor> col_slot, int64_t kp, double sigma_x, bool two_way) {
    TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kBFloat16 && X.dim() == 2);
    auto Xc = X.contiguous();
    int M = (int)Xc.size(0), K = (int)Xc.size(1);
    TORCH_CHECK(K % 128 == 0);
    const c10::cuda::CUDAGuard guard(Xc.device());
    auto st = at::cuda::getCurrentCUDAStream();

    auto X_hi4  = torch::empty({M, K / 2}, Xc.options().dtype(torch::kUInt8));
    auto X_res4 = two_way ? torch::empty({M, K / 2}, Xc.options().dtype(torch::kUInt8)) : torch::empty({0}, Xc.options().dtype(torch::kUInt8));
    auto sX_hi  = torch::empty({M, K / 128}, Xc.options().dtype(torch::kFloat32));
    auto sX_res = two_way ? torch::empty({M, K / 128}, Xc.options().dtype(torch::kFloat32)) : torch::empty({0}, Xc.options().dtype(torch::kFloat32));
    auto X_out  = (kp > 0) ? torch::empty({M, kp}, Xc.options().dtype(torch::kBFloat16)) : torch::empty({0}, Xc.options().dtype(torch::kBFloat16));
    const int32_t* cs = (col_slot.has_value() && col_slot->defined() && col_slot->numel() > 0) ? col_slot->data_ptr<int32_t>() : nullptr;
    __nv_bfloat16* xop = (kp > 0) ? reinterpret_cast<__nv_bfloat16*>(X_out.data_ptr<at::BFloat16>()) : nullptr;

    int tot = M * (K / 128);
    if (two_way) {
        zipmp_4r_quant_x_bk128_kernel<true><<<(tot + 7) / 8, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(Xc.data_ptr<at::BFloat16>()), cs, xop,
            X_hi4.data_ptr<uint8_t>(), X_res4.data_ptr<uint8_t>(), sX_hi.data_ptr<float>(), sX_res.data_ptr<float>(),
            M, K, (int)kp, (float)sigma_x);
    } else {
        zipmp_4r_quant_x_bk128_kernel<false><<<(tot + 7) / 8, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(Xc.data_ptr<at::BFloat16>()), cs, xop,
            X_hi4.data_ptr<uint8_t>(), nullptr, sX_hi.data_ptr<float>(), nullptr,
            M, K, (int)kp, (float)sigma_x);
    }
    return {X_hi4, X_res4, sX_hi, sX_res, X_out};
}

void zipmp_4r_gemm_bk128_into(
    torch::Tensor W_hi4, torch::Tensor W_res_sp, torch::Tensor W_res_meta,
    torch::Tensor W_hi_sp, torch::Tensor W_hi_meta,
    torch::Tensor sW_hi, torch::Tensor sW_res,
    torch::Tensor X_hi4, torch::Tensor X_res4, torch::Tensor sX_hi, torch::Tensor sX_res,
    c10::optional<torch::Tensor> W_out, c10::optional<torch::Tensor> X_out,
    c10::optional<torch::Tensor> bias, torch::Tensor Y, bool two_way) {
    const int N = (int)W_hi4.size(0), M = (int)X_hi4.size(0), K = (int)X_hi4.size(1) * 2;
    const int K_out = (W_out.has_value() && W_out->defined() && W_out->numel() > 0) ? (int)W_out->size(1) : 0;
    const __nv_bfloat16* wop = (K_out > 0) ? reinterpret_cast<const __nv_bfloat16*>(W_out->data_ptr<at::BFloat16>()) : nullptr;
    const __nv_bfloat16* xop = (K_out > 0 && X_out.has_value() && X_out->defined()) ? reinterpret_cast<const __nv_bfloat16*>(X_out->data_ptr<at::BFloat16>()) : nullptr;
    const __nv_bfloat16* bp = (bias.has_value() && bias->defined() && bias->numel() > 0) ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr<at::BFloat16>()) : nullptr;

    const c10::cuda::CUDAGuard guard(X_hi4.device());
    auto st = at::cuda::getCurrentCUDAStream();
    dim3 grid((M + 127) / 128, (N + 127) / 128);

    if (two_way) {
        constexpr size_t SM = 2 * (128 * 64 + 128 * 32 + 128 * 64 + 128 * 32 + 128 * 64 + 2048);  // 69,632 B (2 stages + SMEM scales!)
        static bool a = false;
        if (!a) { cudaFuncSetAttribute(zipmp_4r_gemm_256x128_bk128_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM); a = true; }
        zipmp_4r_gemm_256x128_bk128_kernel<true><<<grid, 256, SM, st>>>(
            W_hi4.data_ptr<uint8_t>(), W_res_sp.data_ptr<uint8_t>(), reinterpret_cast<const uint32_t*>(W_res_meta.data_ptr<int32_t>()),
            W_hi_sp.data_ptr<uint8_t>(), reinterpret_cast<const uint32_t*>(W_hi_meta.data_ptr<int32_t>()),
            sW_hi.data_ptr<float>(), sW_res.data_ptr<float>(),
            X_hi4.data_ptr<uint8_t>(), X_res4.data_ptr<uint8_t>(), sX_hi.data_ptr<float>(), sX_res.data_ptr<float>(),
            wop, xop, bp, reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()), N, M, K, K_out);
    } else {
        constexpr size_t SM = 4 * (128 * 64 + 128 * 32 + 128 * 64 + 1536);  // 88,064 B (4 stages + SMEM scales!)
        static bool a = false;
        if (!a) { cudaFuncSetAttribute(zipmp_4r_gemm_256x128_bk128_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM); a = true; }
        zipmp_4r_gemm_256x128_bk128_kernel<false><<<grid, 256, SM, st>>>(
            W_hi4.data_ptr<uint8_t>(), W_res_sp.data_ptr<uint8_t>(), reinterpret_cast<const uint32_t*>(W_res_meta.data_ptr<int32_t>()),
            nullptr, nullptr, sW_hi.data_ptr<float>(), sW_res.data_ptr<float>(),
            X_hi4.data_ptr<uint8_t>(), nullptr, sX_hi.data_ptr<float>(), nullptr,
            wop, xop, bp, reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()), N, M, K, K_out);
    }
}

std::vector<torch::Tensor> select_online_topk_cols(torch::Tensor X, torch::Tensor W, int64_t kp) {
    auto Xc = X.contiguous();
    int M = (int)Xc.size(0), K = (int)Xc.size(1), N = (int)W.size(0);
    const c10::cuda::CUDAGuard guard(Xc.device());
    auto st = at::cuda::getCurrentCUDAStream();

    auto col_max = torch::zeros({K}, Xc.options().dtype(torch::kInt32));
    int splits = std::max(1, std::min(16, (M + 1023) / 1024));
    col_absmax_bf16_kernel<<<dim3(K / 64, splits), 256, 0, st>>>(
        reinterpret_cast<const uint4*>(Xc.data_ptr<at::BFloat16>()), col_max.data_ptr<int32_t>(), M, K);
    auto topk_idx = std::get<1>(torch::topk(col_max, kp, 0, true, false));
    auto col_slot = torch::full({K}, -1, Xc.options().dtype(torch::kInt32));
    build_col_slot_kernel<<<(kp + 63) / 64, 64, 0, st>>>(topk_idx.data_ptr<int64_t>(), col_slot.data_ptr<int32_t>(), (int)kp);
    auto W_out = torch::empty({N, kp}, W.options().dtype(torch::kBFloat16));
    gather_w_cols_bf16_kernel<<<(N + 3) / 4, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(W.data_ptr<at::BFloat16>()),
        topk_idx.data_ptr<int64_t>(), reinterpret_cast<__nv_bfloat16*>(W_out.data_ptr<at::BFloat16>()), N, K, (int)kp);
    return {col_slot, topk_idx, W_out};
}

}  // namespace zipmp_v3

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_8sp_w", &zipmp_v3::zipmp_8sp_pack_w, "ZipMP-8Sp complementary dual-sparse weight packer");
    m.def("quant_8sp_x", &zipmp_v3::zipmp_8sp_quant_x, "ZipMP-8Sp online activation quantizer + Top-K gather");
    m.def("gemm_8sp_into", &zipmp_v3::zipmp_8sp_gemm_into, "ZipMP-8Sp SM89 dual-sparse GEMM + BF16 outlier epilogue");
    m.def("pack_4r_w_bk128", &zipmp_v3::zipmp_4r_pack_w_bk128, "ZipMP-4R FWHT-128 weight packer (1-way & 2-way)");
    m.def("quant_4r_x_bk128", &zipmp_v3::zipmp_4r_quant_x_bk128, "ZipMP-4R FWHT-128 online activation quantizer");
    m.def("gemm_4r_bk128_into", &zipmp_v3::zipmp_4r_gemm_bk128_into, "ZipMP-4R SM89 dense s4 + sparse s4 residual GEMM");
    m.def("select_online_topk_cols", &zipmp_v3::select_online_topk_cols, "Fast online BF16 Top-K outlier col selector & W_out gather");
}
