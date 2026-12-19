// ZipMP v4 Fused Dynamic-LoRA Epilogue GEMM Engine (SM89 / RTX 4090, STACK:0 LOCAL:0):
//   1. gemm_perrow_128x256_lora_kernel: 490-TOPS PerRow INT8 (KT=64, STAGES=4, single-sync)
//      + optional Top-K BF16 outlier epilogue + 2-stage pipelined in-register BF16 LoRA epilogue
//      (supports both 1-group 2D LoRA [out/fc1/fc2] and 3-group QKV LoRA [N=3*7168, 7168 % 256 == 0]).
//   2. gemm_bk128_128x256_lora_kernel: 415-TOPS Bk=128 MAGIC_I INT8 (KT=128, STAGES=2, NH=4, BF16 scales)
//      100% compatible with existing prepare_weight_ziptc(bk=128) & ZipTC workspace
//      + optional Top-K BF16 outlier epilogue + 2-stage pipelined in-register BF16 LoRA epilogue.
//
// Eliminates secondary HBM read+write of full [M, N] output (up to 1.79 GB/call on fc1, ~3.8 GB/layer)
// while accumulating Z @ B^T in exact FP32 registers before the single BF162 HBM store.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>

namespace zipmp_v4_lora {
namespace {

constexpr int MAGIC_I = 0x4B400000;
constexpr float MAGIC_F = 12582912.0f;
constexpr uint16_t EX_HI_SAFE = 0x7380u;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
  int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__device__ __forceinline__ void mma_s8_acc(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_s8_c(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                         const int (&c)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%10,%11,%12,%13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int CH>
__device__ __forceinline__ int swz(int r, int c) {
  if constexpr (CH == 4) return c ^ ((r >> 1) & 3);
  else return c ^ (r & 7);
}

__device__ __forceinline__ void swizzle_cta8(int grid_m, int grid_n, int& bm, int& bn) {
  const int lin = blockIdx.y * grid_n + blockIdx.x;
  const int grp_sz = grid_n << 3;
  const int grp = lin / grp_sz;
  const int m0 = grp << 3;
  const int rem = lin - grp * grp_sz;
  if (m0 + 8 <= grid_m) {
    bm = m0 + (rem & 7);
    bn = rem >> 3;
  } else {
    const int span = grid_m - m0;
    bm = m0 + (rem % span);
    bn = rem / span;
  }
}

// =============================================================================
// Shared 2-Stage Pipelined In-Register BF16 Low-Rank / Outlier Epilogue
//   Computes acc[MT][NT][4] += A_lr[m0..m0+BM, a_col0..a_col0+K_lr] @ B_lr[n0..n0+BN, 0..K_lr]^T
//   Requires dynamic smem >= 61,440 bytes (2 stages x (128+256) x 80 B).
//   K_lr must be a multiple of 16; if K_lr == 0, exits immediately with zero overhead.
// =============================================================================
template <int BM, int BN, int MT, int NT>
__device__ __forceinline__ void apply_bf16_lowrank_pipelined(
    float (&acc)[MT][NT][4], uint32_t sbase,
    const __nv_bfloat16* __restrict__ A_lr, int a_stride, int a_col0,
    const __nv_bfloat16* __restrict__ B_lr, int b_stride,
    int m0, int n0, int wm, int wn, int M, int N, int K_lr,
    int tid, int a_row_l, int a_ch_l, int b_row_l, int b_ch_l) {
  if (K_lr <= 0 || A_lr == nullptr || B_lr == nullptr) return;
  constexpr int KP_BLK = 32;
  constexpr int LD_KP = KP_BLK * 2 + 16;            // 80 bytes (zero bank conflict for ldmatrix)
  constexpr uint32_t STAGE_B = (BM + BN) * LD_KP;   // 384 * 80 = 30,720 B -> 2 stages = 61,440 B <= 98 KB!
  const int ntiles = (K_lr + KP_BLK - 1) / KP_BLK;

  auto load_tile = [&](int stg, int t) {
    const int kbase = t * KP_BLK;
    const int kcur = min(KP_BLK, K_lr - kbase);
    const int cpr = kcur >> 3;  // 2 (kcur=16) or 4 (kcur=32)
    const uint32_t s = sbase + static_cast<uint32_t>(stg) * STAGE_B;
    for (int i = tid; i < (BM + BN) * cpr; i += 256) {
      int r = i / cpr, c = i % cpr;
      if (r < BM) {
        const bool ok = (m0 + r) < M;
        cp_async16(s + r * LD_KP + c * 16,
                   ok ? (const void*)(A_lr + static_cast<size_t>(m0 + r) * a_stride + a_col0 + kbase + c * 8)
                      : (const void*)A_lr,
                   ok);
      } else {
        r -= BM;
        const bool ok = (n0 + r) < N;
        cp_async16(s + (BM + r) * LD_KP + c * 16,
                   ok ? (const void*)(B_lr + static_cast<size_t>(n0 + r) * b_stride + kbase + c * 8)
                      : (const void*)B_lr,
                   ok);
      }
    }
    cp_commit();
  };

  __syncthreads();
  load_tile(0, 0);

  for (int t = 0; t < ntiles; ++t) {
    const int cur = t & 1;
    const int nxt = cur ^ 1;
    if (t + 1 < ntiles) {
      load_tile(nxt, t + 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();

    const uint32_t sCur = sbase + static_cast<uint32_t>(cur) * STAGE_B;
    const int kcur = min(KP_BLK, K_lr - t * KP_BLK);
    const int nks = kcur >> 4;  // 1 or 2
    for (int ks = 0; ks < nks; ++ks) {
      uint32_t bq[NT][2];
#pragma unroll
      for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
        int r = BM + wn + nt2 * 16 + b_row_l;
        ldsm_x4(bq[2 * nt2][0], bq[2 * nt2][1], bq[2 * nt2 + 1][0], bq[2 * nt2 + 1][1],
                sCur + r * LD_KP + (ks * 2 + b_ch_l) * 16);
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t a[4];
        int r = wm + mt * 16 + a_row_l;
        ldsm_x4(a[0], a[1], a[2], a[3], sCur + r * LD_KP + (ks * 2 + a_ch_l) * 16);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          mma_bf16(acc[mt][nt], a, bq[nt][0], bq[nt][1]);
        }
      }
    }
    if (t + 1 < ntiles) __syncthreads();
  }
}

// =============================================================================
// 1. PerRow INT8 128x256 (KT=64, STAGES=4, 96 KB SMEM) + Top-K + Fused LoRA
// =============================================================================
template <int KT, int STAGES>
__global__ void __launch_bounds__(256, 1)
gemm_perrow_128x256_lora_kernel(
    const int8_t* __restrict__ QX, const float* __restrict__ SX,
    const int8_t* __restrict__ QW, const float* __restrict__ SW,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Yb, int M, int N, int K,
    const __nv_bfloat16* __restrict__ XC, const __nv_bfloat16* __restrict__ WC, int kp,
    const __nv_bfloat16* __restrict__ Z_lora, const __nv_bfloat16* __restrict__ B_lora,
    int lora_r, int lora_z_stride, int lora_group_n) {
  constexpr int BM = 128, BN = 256, WM = 64, WN = 64;
  constexpr int NWN = BN / WN;
  constexpr int MT = WM / 16, NT = WN / 8;
  constexpr int KK = KT / 32;
  constexpr int CH = KT / 16;
  constexpr int A_BYTES = BM * KT;
  constexpr int B_BYTES = BN * KT;
  constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
  constexpr int RPI = 256 / CH;
  constexpr int IA = BM / RPI;
  constexpr int IB = BN / RPI;

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  const int wm = (warp / NWN) * WM, wn = (warp % NWN) * WN;

  int bm = blockIdx.y, bn = blockIdx.x;
  swizzle_cta8(gridDim.y, gridDim.x, bm, bn);
  const int m0 = bm * BM, n0 = bn * BN;
  const int KTILES = K / KT;

  const uint32_t sbase = smem_u32(smem);
  const int cr = tid / CH, cc = tid % CH;
  const int8_t* a_base = QX + static_cast<size_t>(m0 + cr) * K + cc * 16;
  const int8_t* b_base = QW + static_cast<size_t>(n0 + cr) * K + cc * 16;
  const uint32_t a_dst0 = cr * KT + (swz<CH>(cr, cc) << 4);
  const uint32_t b_dst0 = A_BYTES + cr * KT + (swz<CH>(cr, cc) << 4);
  const int a_rows_left = M - m0 - cr;

  auto load_stage = [&](int stage, int kt) {
    const uint32_t s = sbase + stage * STAGE_BYTES;
    const int k0 = kt * KT;
#pragma unroll
    for (int it = 0; it < IA; it++) {
      const bool ok = it * RPI < a_rows_left;
      cp_async16(s + a_dst0 + it * RPI * KT, ok ? a_base + static_cast<size_t>(it * RPI) * K + k0 : QX, ok);
    }
#pragma unroll
    for (int it = 0; it < IB; it++) {
      cp_async16(s + b_dst0 + it * RPI * KT, b_base + static_cast<size_t>(it * RPI) * K + k0, true);
    }
  };

  union {
    int i[MT][NT][4];
    float f[MT][NT][4];
  } acc;
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
      for (int r = 0; r < 4; r++) acc.i[m][n][r] = 0;

#pragma unroll
  for (int s = 0; s < STAGES - 1; s++) {
    if (s < KTILES) load_stage(s, s);
    cp_commit();
  }

  const int a_row_l = (lane & 7) + ((lane >> 3) & 1) * 8, a_ch_l = lane >> 4;
  const int b_row_l = (lane & 7) + (lane >> 4) * 8, b_ch_l = (lane >> 3) & 1;

  int stage = 0, wstage = STAGES - 1;
  uint32_t af[2][MT][4];
  uint32_t bf[2][NT][2];

  cp_wait<STAGES - 2>();
  __syncthreads();
  uint32_t sCur = sbase;
#pragma unroll
  for (int mt = 0; mt < MT; mt++) {
    int r = wm + mt * 16 + a_row_l, c = a_ch_l;
    ldsm_x4(af[0][mt][0], af[0][mt][1], af[0][mt][2], af[0][mt][3], sCur + r * KT + (swz<CH>(r, c) << 4));
  }
#pragma unroll
  for (int nt2 = 0; nt2 < NT / 2; nt2++) {
    int r = wn + nt2 * 16 + b_row_l, c = b_ch_l;
    ldsm_x4(bf[0][2 * nt2][0], bf[0][2 * nt2][1], bf[0][2 * nt2 + 1][0], bf[0][2 * nt2 + 1][1],
            sCur + A_BYTES + r * KT + (swz<CH>(r, c) << 4));
  }

  for (int kt = 0; kt < KTILES; kt++) {
#pragma unroll
    for (int kk = 0; kk < KK; kk++) {
      const int cur = kk & 1;
      const int nxt = cur ^ 1;
      if (kk + 1 < KK) {
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
          int r = wm + mt * 16 + a_row_l, c = (kk + 1) * 2 + a_ch_l;
          ldsm_x4(af[nxt][mt][0], af[nxt][mt][1], af[nxt][mt][2], af[nxt][mt][3],
                  sCur + r * KT + (swz<CH>(r, c) << 4));
        }
#pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; nt2++) {
          int r = wn + nt2 * 16 + b_row_l, c = (kk + 1) * 2 + b_ch_l;
          ldsm_x4(bf[nxt][2 * nt2][0], bf[nxt][2 * nt2][1], bf[nxt][2 * nt2 + 1][0], bf[nxt][2 * nt2 + 1][1],
                  sCur + A_BYTES + r * KT + (swz<CH>(r, c) << 4));
        }
      } else {
        if constexpr (STAGES == 2) __syncthreads();
        int nk = kt + STAGES - 1;
        if (nk < KTILES) load_stage(wstage, nk);
        cp_commit();
        wstage = (wstage == STAGES - 1) ? 0 : wstage + 1;
        stage = (stage == STAGES - 1) ? 0 : stage + 1;
        if (kt + 1 < KTILES) {
          cp_wait<STAGES - 2>();
          __syncthreads();
          sCur = sbase + stage * STAGE_BYTES;
#pragma unroll
          for (int mt = 0; mt < MT; mt++) {
            int r = wm + mt * 16 + a_row_l, c = a_ch_l;
            ldsm_x4(af[nxt][mt][0], af[nxt][mt][1], af[nxt][mt][2], af[nxt][mt][3],
                    sCur + r * KT + (swz<CH>(r, c) << 4));
          }
#pragma unroll
          for (int nt2 = 0; nt2 < NT / 2; nt2++) {
            int r = wn + nt2 * 16 + b_row_l, c = b_ch_l;
            ldsm_x4(bf[nxt][2 * nt2][0], bf[nxt][2 * nt2][1], bf[nxt][2 * nt2 + 1][0], bf[nxt][2 * nt2 + 1][1],
                    sCur + A_BYTES + r * KT + (swz<CH>(r, c) << 4));
          }
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          const int n = (mt & 1) ? (NT - 1 - nt) : nt;
          mma_s8_acc(acc.i[mt][n], af[cur][mt], bf[cur][n][0], bf[cur][n][1]);
        }
      }
    }
  }
  cp_wait<0>();

  // In-place INT32 -> FP32 rescale
  float swv[NT][2];
#pragma unroll
  for (int nt = 0; nt < NT; nt++) {
    float2 s2 = *reinterpret_cast<const float2*>(SW + n0 + wn + nt * 8 + t4 * 2);
    swv[nt][0] = s2.x;
    swv[nt][1] = s2.y;
  }
#pragma unroll
  for (int mt = 0; mt < MT; mt++) {
    const int r0 = m0 + wm + mt * 16 + g, r1 = r0 + 8;
    const float sx0 = (r0 < M) ? SX[r0] : 0.f;
    const float sx1 = (r1 < M) ? SX[r1] : 0.f;
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      acc.f[mt][nt][0] = static_cast<float>(acc.i[mt][nt][0]) * (sx0 * swv[nt][0]);
      acc.f[mt][nt][1] = static_cast<float>(acc.i[mt][nt][1]) * (sx0 * swv[nt][1]);
      acc.f[mt][nt][2] = static_cast<float>(acc.i[mt][nt][2]) * (sx1 * swv[nt][0]);
      acc.f[mt][nt][3] = static_cast<float>(acc.i[mt][nt][3]) * (sx1 * swv[nt][1]);
    }
  }

  // Optional Fused Top-K BF16 Outlier Epilogue
  if (kp > 0) {
    apply_bf16_lowrank_pipelined<BM, BN, MT, NT>(
        acc.f, sbase, XC, kp, 0, WC, kp, m0, n0, wm, wn, M, N, kp,
        tid, a_row_l, a_ch_l, b_row_l, b_ch_l);
  }
  // Optional Fused Dynamic LoRA Epilogue (1-group 2D OR 3-group QKV!)
  if (lora_r > 0) {
    const int z_col0 = (lora_group_n > 0) ? ((n0 / lora_group_n) * lora_r) : 0;
    apply_bf16_lowrank_pipelined<BM, BN, MT, NT>(
        acc.f, sbase, Z_lora, lora_z_stride, z_col0, B_lora, lora_r, m0, n0, wm, wn, M, N, lora_r,
        tid, a_row_l, a_ch_l, b_row_l, b_ch_l);
  }

  // Single Direct Coalesced BF162 Store (+ optional bias)
#pragma unroll
  for (int nt = 0; nt < NT; nt++) {
    const int c = n0 + wn + nt * 8 + t4 * 2;
    const float b0 = (bias != nullptr && c < N) ? __bfloat162float(__ldg(&bias[c])) : 0.f;
    const float b1 = (bias != nullptr && c + 1 < N) ? __bfloat162float(__ldg(&bias[c + 1])) : 0.f;
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      const int r0 = m0 + wm + mt * 16 + g, r1 = r0 + 8;
      if (r0 < M)
        *reinterpret_cast<__nv_bfloat162*>(Yb + static_cast<size_t>(r0) * N + c) =
            __floats2bfloat162_rn(acc.f[mt][nt][0] + b0, acc.f[mt][nt][1] + b1);
      if (r1 < M)
        *reinterpret_cast<__nv_bfloat162*>(Yb + static_cast<size_t>(r1) * N + c) =
            __floats2bfloat162_rn(acc.f[mt][nt][2] + b0, acc.f[mt][nt][3] + b1);
    }
  }
}

// =============================================================================
// 2. Bk=128 MAGIC_I INT8 128x256 (KT=128, STAGES=2, NH=4, BF16 scales) + Top-K + Fused LoRA
//    100% compatible with prepare_weight_ziptc(bk=128) & ZipTC runtime workspace!
// =============================================================================
__global__ void __launch_bounds__(256, 1)
gemm_bk128_128x256_lora_kernel(
    const int8_t* __restrict__ QX, const uint16_t* __restrict__ SX, int ldex,
    const int8_t* __restrict__ QW, const uint16_t* __restrict__ SW, int ldew,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Yb, int M, int N, int K,
    const __nv_bfloat16* __restrict__ XC, const __nv_bfloat16* __restrict__ WC, int kp,
    const __nv_bfloat16* __restrict__ Z_lora, const __nv_bfloat16* __restrict__ B_lora,
    int lora_r, int lora_z_stride, int lora_group_n) {
  constexpr int BM = 128, BN = 256, WM = 64, WN = 64, KT = 128, STAGES = 2, BKB = 128;
  constexpr int NWN = BN / WN, THREADS = 256;
  constexpr int MT = WM / 16, NT = WN / 8, CH = KT / 16, SPB = BKB / 32;  // 4, 8, 8, 4
  constexpr int A_BYTES = BM * KT, B_BYTES = BN * KT;                     // 16384, 32768
  constexpr int EX_OFF = A_BYTES + B_BYTES;                               // 49152
  constexpr int EW_OFF = EX_OFF + BM * 2;                                 // 49408
  constexpr int STAGE_BYTES = ((EW_OFF + BN * 2) + 127) / 128 * 128;      // 49920 -> 2st = 99840 B!

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  const int wm = (warp / NWN) * WM, wn = (warp % NWN) * WN;

  int bm = blockIdx.y, bn = blockIdx.x;
  swizzle_cta8(gridDim.y, gridDim.x, bm, bn);
  const int m0 = bm * BM, n0 = bn * BN;
  const int KTILES = K / KT;

  const uint32_t sbase = smem_u32(smem);
  constexpr int IA = (BM * CH) / THREADS, IB = (BN * CH) / THREADS;  // 4, 8
  constexpr int RPI = THREADS / CH;                                   // 32
  constexpr int ECH = BM / 8 + BN / 8;                                // 48
  const int cr = tid / CH, cc = tid % CH;
  const int8_t* a_base = QX + static_cast<size_t>(m0 + cr) * K + cc * 16;
  const int8_t* b_base = QW + static_cast<size_t>(n0 + cr) * K + cc * 16;
  const uint32_t a_dst0 = cr * KT + (swz<CH>(cr, cc) << 4);
  const uint32_t b_dst0 = A_BYTES + a_dst0;
  const int a_rows_left = M - m0 - cr;

  const char* e_src = nullptr;
  int e_ld = 0;
  uint32_t e_dst = 0;
  const bool e_on = tid < ECH;
  if (e_on) {
    int j = tid;
    if (j < BM / 8) {
      e_src = reinterpret_cast<const char*>(SX + m0) + j * 16;
      e_ld = ldex * 2;
      e_dst = EX_OFF + j * 16;
    } else {
      j -= BM / 8;
      e_src = reinterpret_cast<const char*>(SW + n0) + j * 16;
      e_ld = ldew * 2;
      e_dst = EW_OFF + j * 16;
    }
  }

  auto load_stage = [&](int stage, int kt_abs) {
    const uint32_t s = sbase + stage * STAGE_BYTES;
    const int k0 = kt_abs * KT;
#pragma unroll
    for (int it = 0; it < IA; it++) {
      const bool ok = it * RPI < a_rows_left;
      cp_async16(s + a_dst0 + it * RPI * KT, ok ? a_base + static_cast<size_t>(it * RPI) * K + k0 : QX, ok);
    }
#pragma unroll
    for (int it = 0; it < IB; it++) {
      cp_async16(s + b_dst0 + it * RPI * KT, b_base + static_cast<size_t>(it * RPI) * K + k0, true);
    }
    if (e_on) cp_async16(s + e_dst, e_src + static_cast<size_t>(kt_abs) * e_ld, true);
  };

  float acc[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;
  const int magic4[4] = {MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I};

  if (0 < KTILES) load_stage(0, 0);
  cp_commit();

  const int a_row_l = (lane & 7) + ((lane >> 3) & 1) * 8, a_ch_l = lane >> 4;
  const int b_row_l = (lane & 7) + (lane >> 4) * 8, b_ch_l = (lane >> 3) & 1;

  int stage = 0, wstage = 1;
  for (int kt = 0; kt < KTILES; kt++) {
    cp_wait<0>();
    __syncthreads();
    if (kt + 1 < KTILES) {
      load_stage(wstage, kt + 1);
      cp_commit();
      wstage ^= 1;
    }
    const uint32_t sA = sbase + stage * STAGE_BYTES, sB = sA + A_BYTES;
    const uint16_t* sEX_b = reinterpret_cast<const uint16_t*>(smem + stage * STAGE_BYTES + EX_OFF) + wm + g;
    const uint16_t* sEW_b = reinterpret_cast<const uint16_t*>(smem + stage * STAGE_BYTES + EW_OFF) + wn + t4 * 2;

    constexpr int NH = 4;
#pragma unroll 1
    for (int nh = 0; nh < 2; nh++) {
      const int nt0 = nh * NH;
      int dq[MT][NH][4];
#pragma unroll
      for (int kk = 0; kk < SPB; kk++) {
        uint32_t bq[NH][2];
#pragma unroll
        for (int q2 = 0; q2 < NH / 2; q2++) {
          int r = wn + ((nt0 >> 1) + q2) * 16 + b_row_l, c = kk * 2 + b_ch_l;
          ldsm_x4(bq[2 * q2][0], bq[2 * q2][1], bq[2 * q2 + 1][0], bq[2 * q2 + 1][1],
                  sB + r * KT + (swz<CH>(r, c) << 4));
        }
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
          uint32_t a[4];
          int r = wm + mt * 16 + a_row_l, c = kk * 2 + a_ch_l;
          ldsm_x4(a[0], a[1], a[2], a[3], sA + r * KT + (swz<CH>(r, c) << 4));
#pragma unroll
          for (int q = 0; q < NH; q++) {
            if (kk == 0) mma_s8_c(dq[mt][q], a, bq[q][0], bq[q][1], magic4);
            else mma_s8_c(dq[mt][q], a, bq[q][0], bq[q][1], dq[mt][q]);
          }
        }
      }
      float sw[NH][2];
#pragma unroll
      for (int q = 0; q < NH; q++) {
        uint32_t w2 = *reinterpret_cast<const uint32_t*>(sEW_b + (nt0 + q) * 8);
        sw[q][0] = __uint_as_float(w2 << 16);
        sw[q][1] = __uint_as_float(w2 & 0xFFFF0000u);
      }
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        const uint16_t ex0 = sEX_b[mt * 16], ex1 = sEX_b[mt * 16 + 8];
        const float sx0 = __uint_as_float(static_cast<uint32_t>(ex0) << 16);
        const float sx1 = __uint_as_float(static_cast<uint32_t>(ex1) << 16);
        if (__builtin_expect(ex0 <= EX_HI_SAFE && ex1 <= EX_HI_SAFE, 1)) {
          const float nc0 = sx0 * -MAGIC_F, nc1 = sx1 * -MAGIC_F;
#pragma unroll
          for (int q = 0; q < NH; q++) {
            if (nh == 0) {
              acc[mt][q][0] = fmaf(fmaf(__int_as_float(dq[mt][q][0]), sx0, nc0), sw[q][0], acc[mt][q][0]);
              acc[mt][q][1] = fmaf(fmaf(__int_as_float(dq[mt][q][1]), sx0, nc0), sw[q][1], acc[mt][q][1]);
              acc[mt][q][2] = fmaf(fmaf(__int_as_float(dq[mt][q][2]), sx1, nc1), sw[q][0], acc[mt][q][2]);
              acc[mt][q][3] = fmaf(fmaf(__int_as_float(dq[mt][q][3]), sx1, nc1), sw[q][1], acc[mt][q][3]);
            } else {
              acc[mt][4 + q][0] = fmaf(fmaf(__int_as_float(dq[mt][q][0]), sx0, nc0), sw[q][0], acc[mt][4 + q][0]);
              acc[mt][4 + q][1] = fmaf(fmaf(__int_as_float(dq[mt][q][1]), sx0, nc0), sw[q][1], acc[mt][4 + q][1]);
              acc[mt][4 + q][2] = fmaf(fmaf(__int_as_float(dq[mt][q][2]), sx1, nc1), sw[q][0], acc[mt][4 + q][2]);
              acc[mt][4 + q][3] = fmaf(fmaf(__int_as_float(dq[mt][q][3]), sx1, nc1), sw[q][1], acc[mt][4 + q][3]);
            }
          }
        } else {
#pragma unroll
          for (int q = 0; q < NH; q++) {
            const int idx = (nh == 0) ? q : (4 + q);
            acc[mt][idx][0] = fmaf(__int_as_float(dq[mt][q][0]) - MAGIC_F, sx0 * sw[q][0], acc[mt][idx][0]);
            acc[mt][idx][1] = fmaf(__int_as_float(dq[mt][q][1]) - MAGIC_F, sx0 * sw[q][1], acc[mt][idx][1]);
            acc[mt][idx][2] = fmaf(__int_as_float(dq[mt][q][2]) - MAGIC_F, sx1 * sw[q][0], acc[mt][idx][2]);
            acc[mt][idx][3] = fmaf(__int_as_float(dq[mt][q][3]) - MAGIC_F, sx1 * sw[q][1], acc[mt][idx][3]);
          }
        }
      }
    }
    stage ^= 1;
  }
  cp_wait<0>();

  // Optional Fused Top-K BF16 Outlier Epilogue
  if (kp > 0) {
    apply_bf16_lowrank_pipelined<BM, BN, MT, NT>(
        acc, sbase, XC, kp, 0, WC, kp, m0, n0, wm, wn, M, N, kp,
        tid, a_row_l, a_ch_l, b_row_l, b_ch_l);
  }
  // Optional Fused Dynamic LoRA Epilogue (1-group 2D OR 3-group QKV!)
  if (lora_r > 0) {
    const int z_col0 = (lora_group_n > 0) ? ((n0 / lora_group_n) * lora_r) : 0;
    apply_bf16_lowrank_pipelined<BM, BN, MT, NT>(
        acc, sbase, Z_lora, lora_z_stride, z_col0, B_lora, lora_r, m0, n0, wm, wn, M, N, lora_r,
        tid, a_row_l, a_ch_l, b_row_l, b_ch_l);
  }

  // Single Direct Coalesced BF162 Store (+ optional bias)
#pragma unroll
  for (int nt = 0; nt < NT; nt++) {
    const int c = n0 + wn + nt * 8 + t4 * 2;
    const float b0 = (bias != nullptr && c < N) ? __bfloat162float(__ldg(&bias[c])) : 0.f;
    const float b1 = (bias != nullptr && c + 1 < N) ? __bfloat162float(__ldg(&bias[c + 1])) : 0.f;
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      const int r0 = m0 + wm + mt * 16 + g, r1 = r0 + 8;
      if (r0 < M)
        *reinterpret_cast<__nv_bfloat162*>(Yb + static_cast<size_t>(r0) * N + c) =
            __floats2bfloat162_rn(acc[mt][nt][0] + b0, acc[mt][nt][1] + b1);
      if (r1 < M)
        *reinterpret_cast<__nv_bfloat162*>(Yb + static_cast<size_t>(r1) * N + c) =
            __floats2bfloat162_rn(acc[mt][nt][2] + b0, acc[mt][nt][3] + b1);
    }
  }
}

// =============================================================================
// 3. Fast Bk=128 BF16-Scale Activation Quantizer + Weight-Col Dequant Gather
//    Matches prepare_weight_ziptc(bk=128) layout ([K/128, M] / [K/128, N] BF16)!
// =============================================================================
__device__ __forceinline__ void quant8_subwarp128(const float (&xf)[8], int8_t (&qh)[8], uint16_t& s_u16) {
  constexpr int TPB = 16;  // 128 / 8
  float mx = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) mx = fmaxf(mx, fabsf(xf[i]));
#pragma unroll
  for (int off = 1; off < TPB; off <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off, TPB));
  const __nv_bfloat16 s_bf = __float2bfloat16_rn(mx * (1.0f / 127.0f));
  s_u16 = *reinterpret_cast<const uint16_t*>(&s_bf);
  const float s_hi = __uint_as_float(static_cast<uint32_t>(s_u16) << 16);
  const float inv_hi = (s_hi > 0.f && isfinite(s_hi)) ? __frcp_rn(s_hi) : 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) qh[i] = static_cast<int8_t>(static_cast<int>(rintf(fminf(fmaxf(xf[i] * inv_hi, -127.f), 127.f))));
}

__global__ void quant_x_bk128_bf16_kernel(
    const uint4* __restrict__ X, const int32_t* __restrict__ col_slot,
    uint16_t* __restrict__ X_out, int k_out,
    int8_t* __restrict__ Q, uint16_t* __restrict__ S,
    int M, int K, int Mp) {
  constexpr int TPB = 16;
  const int KB = K >> 7;
  const int m = blockIdx.y;
  const int blk_t = blockIdx.x * blockDim.x + threadIdx.x;
  const int kb = blk_t >> 4;
  const int lane_b = blk_t & 15;
  if (m >= M || kb >= KB) return;
  const int col_base = (kb << 7) + (lane_b << 3);
  const uint4 v = X[static_cast<size_t>(m) * (K >> 3) + (kb << 4) + lane_b];
  const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
  const uint16_t* u16 = reinterpret_cast<const uint16_t*>(&v);
  float xf[8];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    xf[2 * i] = __uint_as_float(w[i] << 16);
    xf[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
  }
  if (col_slot != nullptr && k_out > 0 && X_out != nullptr) {
    const int4 s0 = *reinterpret_cast<const int4*>(col_slot + col_base);
    const int4 s1 = *reinterpret_cast<const int4*>(col_slot + col_base + 4);
    if ((s0.x & s0.y & s0.z & s0.w & s1.x & s1.y & s1.z & s1.w) != -1) {
      const int slots[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
      uint16_t* xrow = X_out + static_cast<size_t>(m) * k_out;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        if (slots[i] >= 0) {
          xrow[slots[i]] = u16[i];
          xf[i] = 0.f;
        }
      }
    }
  }
  int8_t qh[8];
  uint16_t s_u16;
  quant8_subwarp128(xf, qh, s_u16);
  *reinterpret_cast<uint2*>(Q + static_cast<size_t>(m) * K + col_base) = *reinterpret_cast<const uint2*>(qh);
  if (lane_b == 0) S[static_cast<size_t>(kb) * Mp + m] = s_u16;
}

__global__ void gather_w_cols_bk128_bf16_kernel(
    const int8_t* __restrict__ QW, const uint16_t* __restrict__ SW, int ldew,
    const int32_t* __restrict__ idx_i32, __nv_bfloat16* __restrict__ W_out,
    int N, int K, int kp) {
  const long tot = static_cast<long>(N) * kp;
  const long id = static_cast<long>(blockIdx.x) * 256 + threadIdx.x;
  if (id >= tot) return;
  const int n = static_cast<int>(id / kp);
  const int j = static_cast<int>(id - static_cast<long>(n) * kp);
  const int c = __ldg(&idx_i32[j]);
  const int kb = c >> 7;
  const uint16_t sw_u = __ldg(&SW[static_cast<size_t>(kb) * ldew + n]);
  const float sc = __uint_as_float(static_cast<uint32_t>(sw_u) << 16);
  W_out[id] = __float2bfloat16_rn(static_cast<float>(QW[static_cast<size_t>(n) * K + c]) * sc);
}

}  // namespace

void quant_x_bk128_bf16_into(
    torch::Tensor x, c10::optional<torch::Tensor> col_slot, c10::optional<torch::Tensor> x_out,
    torch::Tensor qx, torch::Tensor sx_bf16, int64_t kp) {
  const int M = (int)x.size(0), K = (int)x.size(1);
  const int Mp = (int)sx_bf16.size(1);
  const c10::cuda::CUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const int32_t* cs = (col_slot.has_value() && col_slot->defined() && col_slot->numel() > 0) ? col_slot->data_ptr<int32_t>() : nullptr;
  uint16_t* xop = (kp > 0 && x_out.has_value() && x_out->defined() && x_out->numel() > 0)
                      ? reinterpret_cast<uint16_t*>(x_out->data_ptr<at::BFloat16>())
                      : nullptr;
  int total_t = (K / 128) * 16;
  dim3 grid((total_t + 255) / 256, M);
  quant_x_bk128_bf16_kernel<<<grid, 256, 0, st>>>(
      reinterpret_cast<const uint4*>(x.data_ptr<at::BFloat16>()), cs, xop, (int)kp,
      qx.data_ptr<int8_t>(), reinterpret_cast<uint16_t*>(sx_bf16.data_ptr<at::BFloat16>()),
      M, K, Mp);
}

void gather_w_cols_bk128_bf16_into(
    torch::Tensor qw, torch::Tensor sw_bf16, torch::Tensor idx_i32, torch::Tensor w_out) {
  const int N = (int)qw.size(0), K = (int)qw.size(1), kp = (int)idx_i32.numel();
  const int ldew = (int)sw_bf16.size(1);
  const c10::cuda::CUDAGuard guard(qw.device());
  auto st = at::cuda::getCurrentCUDAStream();
  long tot = static_cast<long>(N) * kp;
  gather_w_cols_bk128_bf16_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, st>>>(
      qw.data_ptr<int8_t>(), reinterpret_cast<const uint16_t*>(sw_bf16.data_ptr<at::BFloat16>()),
      ldew, idx_i32.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16*>(w_out.data_ptr<at::BFloat16>()), N, K, kp);
}

void gemm_perrow_lora_into(
    torch::Tensor qx, torch::Tensor sx, torch::Tensor qw, torch::Tensor sw,
    c10::optional<torch::Tensor> xc, c10::optional<torch::Tensor> wc,
    c10::optional<torch::Tensor> z_lora, c10::optional<torch::Tensor> b_lora, int64_t lora_group_n,
    c10::optional<torch::Tensor> bias, torch::Tensor out) {
  const int M = (int)qx.size(0), K = (int)qx.size(1), N = (int)qw.size(0);
  const int kp = (xc.has_value() && xc->defined() && xc->numel() > 0) ? (int)xc->size(1) : 0;
  const __nv_bfloat16* xcp = (kp > 0) ? reinterpret_cast<const __nv_bfloat16*>(xc->data_ptr<at::BFloat16>()) : nullptr;
  const __nv_bfloat16* wcp = (kp > 0 && wc.has_value() && wc->defined()) ? reinterpret_cast<const __nv_bfloat16*>(wc->data_ptr<at::BFloat16>()) : nullptr;
  const int lora_r = (b_lora.has_value() && b_lora->defined() && b_lora->numel() > 0) ? (int)b_lora->size(1) : 0;
  const int lora_z_stride = (lora_r > 0 && z_lora.has_value() && z_lora->defined()) ? (int)z_lora->size(1) : 0;
  const __nv_bfloat16* zp = (lora_r > 0) ? reinterpret_cast<const __nv_bfloat16*>(z_lora->data_ptr<at::BFloat16>()) : nullptr;
  const __nv_bfloat16* bp_l = (lora_r > 0) ? reinterpret_cast<const __nv_bfloat16*>(b_lora->data_ptr<at::BFloat16>()) : nullptr;
  const __nv_bfloat16* biasp = (bias.has_value() && bias->defined() && bias->numel() > 0)
                                   ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr<at::BFloat16>())
                                   : nullptr;

  const c10::cuda::CUDAGuard guard(qx.device());
  auto st = at::cuda::getCurrentCUDAStream();
  constexpr size_t SM = 4 * (128 + 256) * 64;  // 98,304 B
  static bool set_attr = false;
  if (!set_attr) {
    cudaFuncSetAttribute(gemm_perrow_128x256_lora_kernel<64, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
    set_attr = true;
  }
  dim3 grid((N + 255) / 256, (M + 127) / 128);
  gemm_perrow_128x256_lora_kernel<64, 4><<<grid, 256, SM, st>>>(
      qx.data_ptr<int8_t>(), sx.data_ptr<float>(), qw.data_ptr<int8_t>(), sw.data_ptr<float>(),
      biasp, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), M, N, K,
      xcp, wcp, kp, zp, bp_l, lora_r, lora_z_stride, (int)lora_group_n);
}

void gemm_bk128_lora_into(
    torch::Tensor qx, torch::Tensor sx_bf16, torch::Tensor qw, torch::Tensor sw_bf16,
    c10::optional<torch::Tensor> xc, c10::optional<torch::Tensor> wc,
    c10::optional<torch::Tensor> z_lora, c10::optional<torch::Tensor> b_lora, int64_t lora_group_n,
    c10::optional<torch::Tensor> bias, torch::Tensor out) {
  const int M = (int)qx.size(0), K = (int)qx.size(1), N = (int)qw.size(0);
  const int ldex = (int)sx_bf16.size(1);
  const int ldew = (int)sw_bf16.size(1);
  const int kp = (xc.has_value() && xc->defined() && xc->numel() > 0) ? (int)xc->size(1) : 0;
  const __nv_bfloat16* xcp = (kp > 0) ? reinterpret_cast<const __nv_bfloat16*>(xc->data_ptr<at::BFloat16>()) : nullptr;
  const __nv_bfloat16* wcp = (kp > 0 && wc.has_value() && wc->defined()) ? reinterpret_cast<const __nv_bfloat16*>(wc->data_ptr<at::BFloat16>()) : nullptr;
  const int lora_r = (b_lora.has_value() && b_lora->defined() && b_lora->numel() > 0) ? (int)b_lora->size(1) : 0;
  const int lora_z_stride = (lora_r > 0 && z_lora.has_value() && z_lora->defined()) ? (int)z_lora->size(1) : 0;
  const __nv_bfloat16* zp = (lora_r > 0) ? reinterpret_cast<const __nv_bfloat16*>(z_lora->data_ptr<at::BFloat16>()) : nullptr;
  const __nv_bfloat16* bp_l = (lora_r > 0) ? reinterpret_cast<const __nv_bfloat16*>(b_lora->data_ptr<at::BFloat16>()) : nullptr;
  const __nv_bfloat16* biasp = (bias.has_value() && bias->defined() && bias->numel() > 0)
                                   ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr<at::BFloat16>())
                                   : nullptr;

  const c10::cuda::CUDAGuard guard(qx.device());
  auto st = at::cuda::getCurrentCUDAStream();
  constexpr size_t SM = 2 * 49920;  // 99,840 B
  static bool set_attr = false;
  if (!set_attr) {
    cudaFuncSetAttribute(gemm_bk128_128x256_lora_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
    set_attr = true;
  }
  dim3 grid((N + 255) / 256, (M + 127) / 128);
  gemm_bk128_128x256_lora_kernel<<<grid, 256, SM, st>>>(
      qx.data_ptr<int8_t>(), reinterpret_cast<const uint16_t*>(sx_bf16.data_ptr<at::BFloat16>()), ldex,
      qw.data_ptr<int8_t>(), reinterpret_cast<const uint16_t*>(sw_bf16.data_ptr<at::BFloat16>()), ldew,
      biasp, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), M, N, K,
      xcp, wcp, kp, zp, bp_l, lora_r, lora_z_stride, (int)lora_group_n);
}

}  // namespace zipmp_v4_lora

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm_perrow_lora_into", &zipmp_v4_lora::gemm_perrow_lora_into);
  m.def("gemm_bk128_lora_into", &zipmp_v4_lora::gemm_bk128_lora_into);
  m.def("quant_x_bk128_bf16_into", &zipmp_v4_lora::quant_x_bk128_bf16_into);
  m.def("gather_w_cols_bk128_bf16_into", &zipmp_v4_lora::gather_w_cols_bk128_bf16_into);
}
