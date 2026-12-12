// ZipTC Grouped MoE GEMM: single-launch ragged M-grouped ExpSplit-INT8 GEMM for MoE Prefill (SM89).
// Features:
//   - Zero host-device synchronization (device-side build_moe_tile_map + tight upper-bound grid -> CUDA Graph safe).
//   - Handles arbitrary ragged expert token counts M_e (including M_e=0 empty experts and non-aligned M_e=1,17,255)
//     by loading SX via coalesced uint16_t loads while keeping 100% cp.async16 for QX, QW, SW, XC, WC.
//   - Reuses V4's zero-spill (STACK=0) mainloop + chunked KP_BLK=32 fused BF16 K_out epilogue.
//   - Auto-selects tile size (64x128 / 128x128 / 128x256) from average tokens per expert (M_total / E).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace zmoe {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
  int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                       const int (&c)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%10,%11,%12,%13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c[0]), "r"(c[1]),
        "r"(c[2]), "r"(c[3]));
}

constexpr int MAGIC_I = 0x4B400000;
constexpr float MAGIC_F = 12582912.0f;

template <int CH>
__device__ __forceinline__ int swz(int r, int c) {
  if constexpr (CH == 4) return c ^ ((r >> 1) & 3);
  else return c ^ (r & 7);
}

template <int BM, int BN, int WM, int WN, int KT, int STAGES, int BKB>
struct Cfg {
  static constexpr int NWM = BM / WM, NWN = BN / WN, THREADS = NWM * NWN * 32;
  static constexpr int MT = WM / 16, NT = WN / 8, KK = KT / 32, CH = KT / 16;
  static constexpr int EPB = (KT >= BKB) ? KT / BKB : 1;
  static constexpr int A_BYTES = BM * KT, B_BYTES = BN * KT;
  static constexpr int EX_OFF = A_BYTES + B_BYTES, EW_OFF = EX_OFF + EPB * BM * 2;
  static constexpr int STAGE_BYTES = ((EW_OFF + EPB * BN * 2) + 127) / 128 * 128;
  static constexpr int SMEM = STAGE_BYTES * STAGES;
};

// Build ragged tile map purely on device (supports up to 1024 experts, zero host sync).
template <int BM>
__global__ void build_moe_tile_map(const int* __restrict__ offsets, int E, int2* __restrict__ tile_info,
                                   int* __restrict__ total_tiles) {
  __shared__ int s_base[1025];
  const int tid = threadIdx.x;
  if (tid == 0) {
    int cur = 0;
    for (int e = 0; e < E; e++) {
      s_base[e] = cur;
      int me = offsets[e + 1] - offsets[e];
      cur += (me + BM - 1) / BM;
    }
    s_base[E] = cur;
    *total_tiles = cur;
  }
  __syncthreads();
  for (int e = tid; e < E; e += blockDim.x) {
    int b0 = s_base[e], b1 = s_base[e + 1];
    for (int t = b0; t < b1; t++) tile_info[t] = make_int2(e, t - b0);
  }
}

template <int BM, int BN, int WM, int WN, int KT, int STAGES, int BKB>
__global__ void __launch_bounds__(Cfg<BM, BN, WM, WN, KT, STAGES, BKB>::THREADS, 1)
    moe_gemm_kernel(const int8_t* __restrict__ QX, const uint16_t* __restrict__ SX, int ldex,
                    const int8_t* __restrict__ QW, const uint16_t* __restrict__ SW,
                    float* __restrict__ Yf, __nv_bfloat16* __restrict__ Yb,
                    const int* __restrict__ offsets, const int2* __restrict__ tile_info,
                    const int* __restrict__ total_tiles, int N, int K,
                    const __nv_bfloat16* __restrict__ XC, const __nv_bfloat16* __restrict__ WC, int kp) {
  if ((int)blockIdx.y >= *total_tiles) return;
  const int2 info = tile_info[blockIdx.y];
  const int e_id = info.x, mt_loc = info.y;
  const int m_base = offsets[e_id], m_end = offsets[e_id + 1];
  const int m0 = m_base + mt_loc * BM;
  const int m_valid = m_end - m0;
  if (m_valid <= 0) return;

  using C = Cfg<BM, BN, WM, WN, KT, STAGES, BKB>;
  constexpr int MT = C::MT, NT = C::NT, KK = C::KK, CH = C::CH, EPB = C::EPB;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  const int wm = (warp / C::NWN) * WM, wn = (warp % C::NWN) * WN;
  const int n0 = blockIdx.x * BN;
  const int KTILES = K / KT;
  const uint32_t sbase = smem_u32(smem);

  const int8_t* QW_e = QW + (size_t)e_id * N * K;
  const uint16_t* SW_e = SW + (size_t)e_id * (K / BKB) * N;
  const __nv_bfloat16* WC_e = kp ? (WC + (size_t)e_id * N * kp) : nullptr;

  constexpr int IA = (BM * CH) / C::THREADS, IB = (BN * CH) / C::THREADS;
  constexpr int RPI = C::THREADS / CH;
  const int cr = tid / CH, cc = tid % CH;
  const int8_t* a_base = QX + (size_t)(m0 + cr) * K + cc * 16;
  const int8_t* b_base = QW_e + (size_t)(n0 + cr) * K + cc * 16;
  const uint32_t a_dst0 = cr * KT + (swz<CH>(cr, cc) << 4);
  const uint32_t b_dst0 = C::A_BYTES + a_dst0;
  const int a_rows_left = m_valid - cr;

  // SW uses aligned cp.async16 (N is multiple of BN >= 128)
  constexpr int SW_CH = BN / 8;
  const bool sw_on = tid < EPB * SW_CH;
  const int swe = tid / SW_CH, swj = tid % SW_CH;
  const char* sw_src = sw_on ? (reinterpret_cast<const char*>(SW_e + (size_t)swe * N + n0) + swj * 16) : nullptr;
  const uint32_t sw_dst = C::EW_OFF + swe * BN * 2 + swj * 16;

  auto load_stage = [&](int stage, int kt) {
    const uint32_t s = sbase + stage * C::STAGE_BYTES;
    const int k0 = kt * KT;
#pragma unroll
    for (int it = 0; it < IA; it++) {
      const bool ok = it * RPI < a_rows_left;
      cp_async16(s + a_dst0 + it * RPI * KT, ok ? a_base + (size_t)it * RPI * K + k0 : QX, ok);
    }
#pragma unroll
    for (int it = 0; it < IB; it++)
      cp_async16(s + b_dst0 + it * RPI * KT, b_base + (size_t)it * RPI * K + k0, true);
    if (sw_on) cp_async16(s + sw_dst, sw_src + (size_t)(k0 / BKB) * N * 2, true);
    // SX loaded with coalesced uint16_t (supports arbitrary unaligned expert_offsets[e]!)
    uint16_t* ex_dst = reinterpret_cast<uint16_t*>(smem + stage * C::STAGE_BYTES + C::EX_OFF);
    const int kb0 = k0 / BKB;
    for (int idx = tid; idx < EPB * BM; idx += C::THREADS) {
      int eb = idx / BM, mr = idx % BM;
      ex_dst[idx] = (mr < m_valid) ? SX[(size_t)(kb0 + eb) * ldex + m0 + mr] : (uint16_t)0;
    }
  };

  float acc[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;
  int iacc[(BKB > KT) ? MT : 1][(BKB > KT) ? NT : 1][4];
  const int magic4[4] = {MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I};

#pragma unroll
  for (int s = 0; s < STAGES - 1; s++) {
    if (s < KTILES) load_stage(s, s);
    cp_commit();
  }

  const int a_row_l = (lane & 7) + ((lane >> 3) & 1) * 8, a_ch_l = lane >> 4;
  const int b_row_l = (lane & 7) + (lane >> 4) * 8, b_ch_l = (lane >> 3) & 1;

  int stage = 0, wstage = STAGES - 1;
  for (int kt = 0; kt < KTILES; kt++) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    {
      int nk = kt + STAGES - 1;
      if (nk < KTILES) load_stage(wstage, nk);
      cp_commit();
      wstage = (wstage == STAGES - 1) ? 0 : wstage + 1;
    }
    const uint32_t sA = sbase + stage * C::STAGE_BYTES, sB = sA + C::A_BYTES;
    const uint16_t* sEX = reinterpret_cast<const uint16_t*>(smem + stage * C::STAGE_BYTES + C::EX_OFF);
    const uint16_t* sEW = reinterpret_cast<const uint16_t*>(smem + stage * C::STAGE_BYTES + C::EW_OFF);

    auto ldA = [&](uint32_t (&a)[4], int kk, int mt) {
      int r = wm + mt * 16 + a_row_l, c = kk * 2 + a_ch_l;
      ldsm_x4(a[0], a[1], a[2], a[3], sA + r * KT + (swz<CH>(r, c) << 4));
    };
    auto ldB_pair = [&](uint32_t& b00, uint32_t& b01, uint32_t& b10, uint32_t& b11, int kk, int nt2) {
      int r = wn + nt2 * 16 + b_row_l, c = kk * 2 + b_ch_l;
      ldsm_x4(b00, b01, b10, b11, sB + r * KT + (swz<CH>(r, c) << 4));
    };

    if constexpr (BKB <= KT) {
      constexpr int SPB = BKB / 32;
#pragma unroll
      for (int sb = 0; sb < EPB; sb++) {
        const uint16_t* sEW_b = sEW + sb * BN + wn + t4 * 2;
        const uint16_t* sEX_b = sEX + sb * BM + wm + g;
        if constexpr (MT == 4 && NT == 8) {
          // Zero-spill 4x4 half-strip (V4 champion for 128x256!)
          constexpr int NH = 4;
#pragma unroll 1
          for (int nh = 0; nh < 2; nh++) {
            const int nt0 = nh * NH;
            int dq[MT][NH][4];
#pragma unroll
            for (int kk = 0; kk < SPB; kk++) {
              const int ks = sb * SPB + kk;
              uint32_t bq[NH][2];
#pragma unroll
              for (int q2 = 0; q2 < NH / 2; q2++)
                ldB_pair(bq[2 * q2][0], bq[2 * q2][1], bq[2 * q2 + 1][0], bq[2 * q2 + 1][1], ks, (nt0 >> 1) + q2);
#pragma unroll
              for (int mt = 0; mt < MT; mt++) {
                uint32_t a[4];
                ldA(a, ks, mt);
#pragma unroll
                for (int q = 0; q < NH; q++) {
                  if (kk == 0) mma_s8(dq[mt][q], a, bq[q][0], bq[q][1], magic4);
                  else mma_s8(dq[mt][q], a, bq[q][0], bq[q][1], dq[mt][q]);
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
              const float sx0 = __uint_as_float((uint32_t)sEX_b[mt * 16] << 16);
              const float sx1 = __uint_as_float((uint32_t)sEX_b[mt * 16 + 8] << 16);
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
            }
          }
        } else {
          int dq[MT][NT][4];
#pragma unroll
          for (int kk = 0; kk < SPB; kk++) {
            const int ks = sb * SPB + kk;
            uint32_t bq[NT][2];
#pragma unroll
            for (int nt2 = 0; nt2 < NT / 2; nt2++)
              ldB_pair(bq[2 * nt2][0], bq[2 * nt2][1], bq[2 * nt2 + 1][0], bq[2 * nt2 + 1][1], ks, nt2);
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
              uint32_t a[4];
              ldA(a, ks, mt);
#pragma unroll
              for (int nt = 0; nt < NT; nt++) {
                if (kk == 0) mma_s8(dq[mt][nt], a, bq[nt][0], bq[nt][1], magic4);
                else mma_s8(dq[mt][nt], a, bq[nt][0], bq[nt][1], dq[mt][nt]);
              }
            }
          }
          float sw[NT][2];
#pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            uint32_t w2 = *reinterpret_cast<const uint32_t*>(sEW_b + nt * 8);
            sw[nt][0] = __uint_as_float(w2 << 16);
            sw[nt][1] = __uint_as_float(w2 & 0xFFFF0000u);
          }
#pragma unroll
          for (int mt = 0; mt < MT; mt++) {
            const float sx0 = __uint_as_float((uint32_t)sEX_b[mt * 16] << 16);
            const float sx1 = __uint_as_float((uint32_t)sEX_b[mt * 16 + 8] << 16);
            const float nc0 = sx0 * -MAGIC_F, nc1 = sx1 * -MAGIC_F;
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
              acc[mt][nt][0] = fmaf(fmaf(__int_as_float(dq[mt][nt][0]), sx0, nc0), sw[nt][0], acc[mt][nt][0]);
              acc[mt][nt][1] = fmaf(fmaf(__int_as_float(dq[mt][nt][1]), sx0, nc0), sw[nt][1], acc[mt][nt][1]);
              acc[mt][nt][2] = fmaf(fmaf(__int_as_float(dq[mt][nt][2]), sx1, nc1), sw[nt][0], acc[mt][nt][2]);
              acc[mt][nt][3] = fmaf(fmaf(__int_as_float(dq[mt][nt][3]), sx1, nc1), sw[nt][1], acc[mt][nt][3]);
            }
          }
        }
      }
    } else {
      constexpr int TPB = BKB / KT;
      const bool first = (kt % TPB) == 0, last = (kt % TPB) == TPB - 1;
#pragma unroll
      for (int kk = 0; kk < KK; kk++) {
        uint32_t bq[NT][2];
#pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; nt2++)
          ldB_pair(bq[2 * nt2][0], bq[2 * nt2][1], bq[2 * nt2 + 1][0], bq[2 * nt2 + 1][1], kk, nt2);
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
          uint32_t a[4];
          ldA(a, kk, mt);
#pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            if (first && kk == 0) mma_s8(iacc[mt][nt], a, bq[nt][0], bq[nt][1], magic4);
            else mma_s8(iacc[mt][nt], a, bq[nt][0], bq[nt][1], iacc[mt][nt]);
          }
        }
      }
      if (last) {
        const uint16_t* sEW_b = sEW + wn + t4 * 2;
        const uint16_t* sEX_b = sEX + wm + g;
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
          const float sx0 = __uint_as_float((uint32_t)sEX_b[mt * 16] << 16);
          const float sx1 = __uint_as_float((uint32_t)sEX_b[mt * 16 + 8] << 16);
          const float nc0 = sx0 * -MAGIC_F, nc1 = sx1 * -MAGIC_F;
#pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            uint32_t w2 = *reinterpret_cast<const uint32_t*>(sEW_b + nt * 8);
            const float sw0 = __uint_as_float(w2 << 16);
            const float sw1 = __uint_as_float(w2 & 0xFFFF0000u);
            const int* d = iacc[mt][nt];
            acc[mt][nt][0] = fmaf(fmaf(__int_as_float(d[0]), sx0, nc0), sw0, acc[mt][nt][0]);
            acc[mt][nt][1] = fmaf(fmaf(__int_as_float(d[1]), sx0, nc0), sw1, acc[mt][nt][1]);
            acc[mt][nt][2] = fmaf(fmaf(__int_as_float(d[2]), sx1, nc1), sw0, acc[mt][nt][2]);
            acc[mt][nt][3] = fmaf(fmaf(__int_as_float(d[3]), sx1, nc1), sw1, acc[mt][nt][3]);
          }
        }
      }
    }
    stage = (stage == STAGES - 1) ? 0 : stage + 1;
  }
  cp_wait<0>();

  // ---------------- Chunked dense BF16 K_out epilogue (exact, per-expert WC_e)
  if (kp > 0) {
    constexpr int KP_BLK = 32;
    constexpr int LD_KP = KP_BLK * 2 + 16;
    for (int kbase = 0; kbase < kp; kbase += KP_BLK) {
      const int kcur = min(KP_BLK, kp - kbase);
      const int cpr = kcur / 8;
      __syncthreads();
      for (int i = tid; i < (BM + BN) * cpr; i += C::THREADS) {
        int r = i / cpr, c = i % cpr;
        if (r < BM) {
          bool ok = r < m_valid;
          cp_async16(sbase + r * LD_KP + c * 16,
                     ok ? (const void*)(XC + (size_t)(m0 + r) * kp + kbase + c * 8) : (const void*)XC, ok);
        } else {
          r -= BM;
          cp_async16(sbase + (BM + r) * LD_KP + c * 16, WC_e + (size_t)(n0 + r) * kp + kbase + c * 8, true);
        }
      }
      cp_commit();
      cp_wait<0>();
      __syncthreads();
      for (int ks = 0; ks < kcur / 16; ks++) {
        uint32_t bq[NT][2];
#pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; nt2++) {
          int r = BM + wn + nt2 * 16 + b_row_l;
          ldsm_x4(bq[2 * nt2][0], bq[2 * nt2][1], bq[2 * nt2 + 1][0], bq[2 * nt2 + 1][1],
                  sbase + r * LD_KP + (ks * 2 + b_ch_l) * 16);
        }
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
          uint32_t a[4];
          int r = wm + mt * 16 + a_row_l;
          ldsm_x4(a[0], a[1], a[2], a[3], sbase + r * LD_KP + (ks * 2 + a_ch_l) * 16);
#pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            float* d = acc[mt][nt];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                "{%0,%1,%2,%3};\n"
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(bq[nt][0]), "r"(bq[nt][1]));
          }
        }
      }
    }
  }

  // ---------------- Epilogue (bounded to expert's valid rows [m0, m_end))
#pragma unroll
  for (int mt = 0; mt < MT; mt++)
#pragma unroll
    for (int h = 0; h < 2; h++) {
      int r_loc = wm + mt * 16 + g + h * 8;
      if (r_loc >= m_valid) continue;
      int r = m0 + r_loc;
#pragma unroll
      for (int nt = 0; nt < NT; nt++) {
        int c = n0 + wn + nt * 8 + t4 * 2;
        if (Yf)
          *reinterpret_cast<float2*>(Yf + (size_t)r * N + c) =
              make_float2(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
        else
          *reinterpret_cast<__nv_bfloat162*>(Yb + (size_t)r * N + c) =
              __floats2bfloat162_rn(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
      }
    }
}

}  // namespace zmoe

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

template <int BM, int BN, int WM, int WN, int KT, int ST, int BKB>
static void launch_moe(const torch::Tensor& qx, const torch::Tensor& sx, const torch::Tensor& qw,
                       const torch::Tensor& sw, const torch::Tensor& xc, const torch::Tensor& wc,
                       const torch::Tensor& offsets, int kp, torch::Tensor& Y, bool out_fp32) {
  using C = zmoe::Cfg<BM, BN, WM, WN, KT, ST, BKB>;
  const int M_tot = qx.size(0), K = qx.size(1), E = qw.size(0), N = qw.size(1);
  TORCH_CHECK(E <= 1024 && N % BN == 0 && K % KT == 0 && K % BKB == 0, "moe shape/tile check");
  const int max_m_tiles = (M_tot / BM) + E;
  auto tile_info = torch::empty({max_m_tiles * 2}, offsets.options());
  auto tot_tiles = torch::empty({1}, offsets.options());
  auto st = at::cuda::getCurrentCUDAStream();
  zmoe::build_moe_tile_map<BM><<<1, 256, 0, st>>>(
      offsets.data_ptr<int>(), E, reinterpret_cast<int2*>(tile_info.data_ptr<int>()), tot_tiles.data_ptr<int>());

  auto kern = zmoe::moe_gemm_kernel<BM, BN, WM, WN, KT, ST, BKB>;
  static bool attr[16] = {};
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev < 0 || dev >= 16 || !attr[dev]) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    if (dev >= 0 && dev < 16) attr[dev] = true;
  }
  dim3 grid(N / BN, max_m_tiles);
  kern<<<grid, C::THREADS, C::SMEM, st>>>(
      qx.data_ptr<int8_t>(), reinterpret_cast<const uint16_t*>(sx.data_ptr<at::BFloat16>()), (int)sx.stride(0),
      qw.data_ptr<int8_t>(), reinterpret_cast<const uint16_t*>(sw.data_ptr<at::BFloat16>()),
      out_fp32 ? Y.data_ptr<float>() : nullptr,
      out_fp32 ? nullptr : reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()),
      offsets.data_ptr<int>(), reinterpret_cast<const int2*>(tile_info.data_ptr<int>()), tot_tiles.data_ptr<int>(),
      N, K, kp ? reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr<at::BFloat16>()) : nullptr,
      kp ? reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr<at::BFloat16>()) : nullptr, kp);
}

// cfg: 0 = 64x128 (small M_e / skewed), 1 = 128x128 (medium M_e), 2 = 128x256 (large M_e), -1 = auto
torch::Tensor ziptc_moe_grouped_gemm(torch::Tensor qx, torch::Tensor sx, torch::Tensor qw, torch::Tensor sw,
                                     torch::Tensor xc, torch::Tensor wc, torch::Tensor expert_offsets,
                                     int64_t bk, bool out_fp32, int64_t cfg) {
  const int M_tot = qx.size(0), E = qw.size(0), N = qw.size(1);
  const int kp = xc.numel() ? (int)xc.size(1) : 0;
  auto Y = torch::empty({M_tot, N}, qx.options().dtype(out_fp32 ? torch::kFloat32 : torch::kBFloat16));
  if (M_tot == 0) return Y;
  if (cfg < 0) {
    int avg_m = M_tot / std::max(E, 1);
    if (avg_m >= 512 && N % 256 == 0) cfg = 2;
    else if (avg_m >= 160) cfg = 1;
    else cfg = 0;
  }
  auto go = [&](auto bk_tag) {
    constexpr int BKB = decltype(bk_tag)::value;
    if (cfg == 0) launch_moe<64, 128, 32, 64, 64, 4, BKB>(qx, sx, qw, sw, xc, wc, expert_offsets, kp, Y, out_fp32);
    else if (cfg == 1) launch_moe<128, 128, 64, 32, 64, 4, BKB>(qx, sx, qw, sw, xc, wc, expert_offsets, kp, Y, out_fp32);
    else if (cfg == 2) launch_moe<128, 256, 64, 64, 128, 2, BKB>(qx, sx, qw, sw, xc, wc, expert_offsets, kp, Y, out_fp32);
    else TORCH_CHECK(false, "bad moe cfg");
  };
  if (bk == 64) go(std::integral_constant<int, 64>{});
  else if (bk == 128) go(std::integral_constant<int, 128>{});
  else TORCH_CHECK(false, "moe: bk in {64,128}");
  return Y;
}
