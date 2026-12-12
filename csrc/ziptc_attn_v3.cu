// ZipTC-Attention V3: Phase-Staggered Ping-Pong SMEM (2 CTAs/SM @ BKV=128) + Vectorized Pre-Pass (SM89).
// Key architectural breakthroughs over V2 (guided by logs/ncu_attn_v2.log):
//   1. Q SMEM Reclamation + Phase-Staggered K/V Ping-Pong SMEM:
//      Once Q is loaded into qf[4][4] registers, Q's SMEM is reclaimed; K[j] and V[j] share 36.5 KB SMEM
//      total (V[j] loads via cp.async during QK^T(j)+Softmax; K[j+1] loads via cp.async during PV(j)).
//      Unlocks 2 ASYNCHRONOUS CTAs/SM at BKV=128 -> combines V2 c1's 2-CTA occupancy WITH c2's half O-rescale!
//   2. SQ/NQ stored in SMEM (~1 KB) + double-buffered dv[2][4][4] overlapped PV rescale -> STACK=0!
//   3. Vectorized coalesced uint4 k_mean kernel (16x fewer memory transactions than scalar k_mean) +
//      eliminated torch::zeros(sk) memset pass.
//   4. Overflow-proof E_q/E_k <= 237 guard + safe masked-row Log2 P_u8 bias.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace za3 {

constexpr int D = 128;
constexpr int MAGIC_I = 0x4B400000;
constexpr float MAGIC_F = 12582912.0f;
constexpr float LOG2_255 = 7.9943528f;
constexpr float INV_255 = 1.0f / 255.0f;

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
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int c0, int c1,
                                       int c2, int c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
__device__ __forceinline__ void mma_u8s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int c0, int c1,
                                         int c2, int c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float pow2f(int e) { return __int_as_float((e + 127) << 23); }

// Vectorized 100%-coalesced uint4 K-mean kernel: 256 threads = 16 stripes x 16 uint4 chunks (D=128)
__global__ void __launch_bounds__(256)
    k_mean_vec(const uint4* __restrict__ K, float* __restrict__ mean, int N) {
  __shared__ float sm[16][D];
  const int bh = blockIdx.x, tid = threadIdx.x;
  const int r_id = tid >> 4, c8 = tid & 15;
  const uint4* base = K + (size_t)bh * N * 16;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int n = r_id; n < N; n += 16) {
    uint4 v = base[(size_t)n * 16 + c8];
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      acc[2 * j] += __uint_as_float(w[j] << 16);
      acc[2 * j + 1] += __uint_as_float(w[j] & 0xFFFF0000u);
    }
  }
#pragma unroll
  for (int j = 0; j < 8; j++) sm[r_id][c8 * 8 + j] = acc[j];
  __syncthreads();
  if (tid < D) {
    float s = 0.f;
#pragma unroll
    for (int r = 0; r < 16; r++) s += sm[r][tid];
    mean[(size_t)bh * D + tid] = s / (float)N;
  }
}

// Q/K block-shared-exponent quantizer (also zeroes tail SK rows [N, Np) -> eliminates torch::zeros(sk)!)
template <int BKQ>
__global__ void quant_qk_v3(const uint4* __restrict__ X, const float* __restrict__ mean, int N, int Np,
                            int8_t* __restrict__ Q8, float* __restrict__ S, float extra, int BH) {
  const long gid = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const long row_all = gid >> 4;
  const int c8 = gid & 15;
  const int bh = (int)(row_all / Np);
  const int r_in = (int)(row_all - (long)bh * Np);
  if (bh >= BH) return;
  const bool valid = r_in < N;
  if (!valid) {
    if ((c8 % (BKQ / 8)) == 0) S[row_all * (D / BKQ) + c8 / (BKQ / 8)] = 0.f;
    return;
  }
  const long x_idx = ((long)bh * N + r_in) * 16 + c8;
  uint4 v = X[x_idx];
  const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
  float x[8];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    x[2 * j] = __uint_as_float(w[j] << 16);
    x[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
  }
  if (mean) {
    const float* mrow = mean + (size_t)bh * D + c8 * 8;
#pragma unroll
    for (int j = 0; j < 8; j++) x[j] -= mrow[j];
  }
  float mx = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) mx = fmaxf(mx, fabsf(x[j]));
#pragma unroll
  for (int o = 1; o < BKQ / 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  int E = (__float_as_int(mx) >> 23) & 0xFF;
  if (E > 237 && E < 255) E = 237;  // overflow-proof guard for magic-bias nc = sq * -MAGIC_F
  const float s = E >= 7 ? pow2f(133 - E) : 0.f;
  uint32_t f[8];
#pragma unroll
  for (int j = 0; j < 8; j++)
    f[j] = __float_as_uint(fminf(fmaxf(fmaf(x[j], s, MAGIC_F), MAGIC_F - 127.f), MAGIC_F + 127.f));
  uint2 q;
  q.x = __byte_perm(__byte_perm(f[0], f[1], 0x0040), __byte_perm(f[2], f[3], 0x0040), 0x5410);
  q.y = __byte_perm(__byte_perm(f[4], f[5], 0x0040), __byte_perm(f[6], f[7], 0x0040), 0x5410);
  reinterpret_cast<uint2*>(Q8)[x_idx] = q;
  if ((c8 % (BKQ / 8)) == 0) S[row_all * (D / BKQ) + c8 / (BKQ / 8)] = (E >= 7 ? pow2f(E - 133) : 0.f) * extra;
}

__device__ __forceinline__ int vperm(int p) {
  int s = p >> 5, pp = p & 31, half = pp >> 4, q = pp & 15, t = q >> 2, r = q & 3, jj = r >> 1, e = r & 1;
  return 8 * (4 * s + 2 * half + jj) + 2 * t + e;
}

// Fast 256-thread V quantizer (BKV=128): 256 threads load 128x128 tile in 8 coalesced uint4 iters;
// first 128 threads quantize channels d=0..127 (high SM occupancy & bandwidth).
template <int BKV>
__global__ void __launch_bounds__(128, 2)
    quant_v_v3(const __nv_bfloat16* __restrict__ V, int N, int Np, int8_t* __restrict__ Vt, float* __restrict__ SV) {
  __shared__ __nv_bfloat16 tile[BKV][D + 8];
  const int bh = blockIdx.y, kt = blockIdx.x, tid = threadIdx.x;
  const int ntiles = Np / BKV;
  const __nv_bfloat16* src = V + ((size_t)bh * N + kt * BKV) * D;
  constexpr int ITERS = (BKV * (D / 8)) / 128;
#pragma unroll
  for (int it = 0; it < ITERS; it++) {
    int idx = tid + it * 128;
    int r = idx >> 4, c = idx & 15;
    uint4 v = (kt * BKV + r < N) ? *reinterpret_cast<const uint4*>(src + (size_t)r * D + c * 8) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&tile[r][c * 8]) = v;
  }
  __syncthreads();
  const int d = tid;
  float mx = 0.f;
#pragma unroll
  for (int k = 0; k < BKV; k++) mx = fmaxf(mx, fabsf(__bfloat162float(tile[k][d])));
  int E = (__float_as_int(mx) >> 23) & 0xFF;
  if (E > 237 && E < 255) E = 237;
  const float s = E >= 7 ? pow2f(133 - E) : 0.f;
  SV[((size_t)bh * ntiles + kt) * D + d] = E >= 7 ? pow2f(E - 133) : 0.f;
  uint4* dst = reinterpret_cast<uint4*>(Vt + (((size_t)bh * ntiles + kt) * D + d) * BKV);
#pragma unroll
  for (int c4 = 0; c4 < BKV / 16; c4++) {
    uint32_t out[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      uint32_t f[4];
#pragma unroll
      for (int u = 0; u < 4; u++) {
        float x = __bfloat162float(tile[vperm(c4 * 16 + i * 4 + u)][d]);
        f[u] = __float_as_uint(fminf(fmaxf(fmaf(x, s, MAGIC_F), MAGIC_F - 127.f), MAGIC_F + 127.f));
      }
      out[i] = __byte_perm(__byte_perm(f[0], f[1], 0x0040), __byte_perm(f[2], f[3], 0x0040), 0x5410);
    }
    dst[c4] = make_uint4(out[0], out[1], out[2], out[3]);
  }
}

// Phase-Staggered Ping-Pong SMEM Layout:
//   - Prologue uses [0, BQ*D) for Q -> reclaimed immediately after ldmatrix into qf[4][4]!
//   - Mainloop uses K_OFF=0 (BKV*D=16KB), V_OFF=16KB (D*BKV=16KB), SK (<=2KB), SV (512B), SQ+NQ (<=2KB).
//   - Total SMEM for BQ=64, BKV=128 is ONLY ~36.5 KB -> fits 2 FULL ASYNC CTAs/SM on SM89 (73 KB <= 100 KB)!
template <int BQ, int BKV, int BKQ>
struct SmemV3 {
  static constexpr int NB = D / BKQ;
  static constexpr int K_OFF = 0;
  static constexpr int K_BYTES = BKV * D;                           // 16 KB (reuses Q_OFF=0, BQ*D <= 16 KB!)
  static constexpr int V_OFF = K_OFF + K_BYTES;                     // 16 KB
  static constexpr int V_BYTES = D * BKV;                           // 16 KB
  static constexpr int SK_OFF = V_OFF + V_BYTES;                    // 32 KB
  static constexpr int SK_BYTES = NB * BKV * 4;                     // 512..2048 B
  static constexpr int SV_OFF = SK_OFF + SK_BYTES;
  static constexpr int SV_BYTES = D * 4;                            // 512 B
  static constexpr int SQ_OFF = SV_OFF + SV_BYTES;                  // persists across loop (not touched by K/V!)
  static constexpr int SQ_BYTES = BQ * NB * 4;                      // 512..2048 B
  static constexpr int TOTAL = ((SQ_OFF + SQ_BYTES) + 127) / 128 * 128;
};

template <int CH>
__device__ __forceinline__ int vswz(int r, int c) {
  if constexpr (CH == 4) return c ^ ((r >> 1) & 3);
  else return c ^ (r & 7);
}

template <int BQ, int BKV, int BKQ, bool CAUSAL, int MIN_CTA>
__global__ void __launch_bounds__((BQ / 16) * 32, MIN_CTA)
    attn_v3_fwd(const int8_t* __restrict__ Q8, const float* __restrict__ SQ, const int8_t* __restrict__ K8,
                const float* __restrict__ SK, const int8_t* __restrict__ Vt, const float* __restrict__ SV,
                __nv_bfloat16* __restrict__ O, int H, int Hkv, int N, int Np) {
  using L = SmemV3<BQ, BKV, BKQ>;
  constexpr int THREADS = (BQ / 16) * 32;
  constexpr int NB = L::NB, SPB = BKQ / 32;
  constexpr int NTK = BKV / 8;   // 16 for BKV=128
  constexpr int KST = BKV / 32;  // 4 for BKV=128
  constexpr int VCH = BKV / 16;  // 8 for BKV=128

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int qb = blockIdx.x, h = blockIdx.y, b = blockIdx.z, hk = h / (H / Hkv);
  const size_t bh = (size_t)b * H + h, bhk = (size_t)b * Hkv + hk;
  const int q0 = qb * BQ;
  const uint32_t sbase = smem_u32(smem);
  const int8_t* Qg = Q8 + (bh * N + q0) * D;
  const int8_t* Kg = K8 + bhk * N * D;
  const int8_t* Vg = Vt + bhk * (size_t)Np * D;
  const float* SKg = SK + bhk * Np * NB;
  const float* SVg = SV + bhk * (Np / BKV) * D;
  const int ntiles_all = (N + BKV - 1) / BKV;
  const int ntiles = CAUSAL ? min(ntiles_all, (q0 + BQ + BKV - 1) / BKV) : ntiles_all;

  // 1. Prologue: load Q into smem[0..BQ*D) and SQ into smem[SQ_OFF..]
  {
    constexpr int Q_IT = (BQ * 8) / THREADS;
#pragma unroll
    for (int it = 0; it < Q_IT; it++) {
      int i = tid + it * THREADS, r = i >> 3, c = i & 7;
      bool ok = q0 + r < N;
      cp_async16(sbase + r * D + ((c ^ (r & 7)) << 4),
                 ok ? (const void*)(Qg + (size_t)r * D + c * 16) : (const void*)Q8, ok);
    }
    float* sSQ = reinterpret_cast<float*>(smem + L::SQ_OFF);
    for (int idx = tid; idx < BQ * NB; idx += THREADS) {
      int r = idx / NB, bb = idx % NB;
      sSQ[idx] = (q0 + r < N) ? SQ[(bh * N + q0 + r) * NB + bb] : 0.f;
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
  }

  const int a_row_l = (lane & 7) + ((lane >> 3) & 1) * 8, a_ch_l = lane >> 4;
  const int b_row_l = (lane & 7) + (lane >> 4) * 8, b_ch_l = (lane >> 3) & 1;
  const int wq = warp * 16;
  const int rq0 = q0 + wq + g, rq1 = rq0 + 8;

  // Load Q fragments into registers, then sync to reclaim smem[0..BQ*D) for K!
  uint32_t qf[4][4];
#pragma unroll
  for (int kk = 0; kk < 4; kk++) {
    int r = wq + a_row_l, c = kk * 2 + a_ch_l;
    ldsm_x4(qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], sbase + r * D + ((c ^ (r & 7)) << 4));
  }
  __syncthreads();

  auto load_k = [&](int j) {
    const int k0 = j * BKV;
    constexpr int K_IT = (BKV * 8) / THREADS;
#pragma unroll
    for (int it = 0; it < K_IT; it++) {
      int i = tid + it * THREADS, r = i >> 3, c = i & 7;
      bool ok = k0 + r < N;
      cp_async16(sbase + L::K_OFF + r * D + ((c ^ (r & 7)) << 4),
                 ok ? (const void*)(Kg + (size_t)(k0 + r) * D + c * 16) : (const void*)K8, ok);
    }
    constexpr int SK_CH = (NB * BKV) / 4;
    for (int i = tid; i < SK_CH; i += THREADS) {
      cp_async16(sbase + L::SK_OFF + i * 16, SKg + (size_t)k0 * NB + i * 4, true);
    }
  };
  auto load_v = [&](int j) {
    const int8_t* Vtile = Vg + (size_t)j * D * BKV;
    constexpr int V_IT = (D * VCH) / THREADS;
#pragma unroll
    for (int it = 0; it < V_IT; it++) {
      int i = tid + it * THREADS, r = i / VCH, c = i % VCH;
      cp_async16(sbase + L::V_OFF + r * BKV + (vswz<VCH>(r, c) << 4), Vtile + (size_t)r * BKV + c * 16, true);
    }
    if (tid < D / 4) {
      cp_async16(sbase + L::SV_OFF + tid * 16, SVg + (size_t)j * D + tid * 4, true);
    }
  };

  // Prefetch K[0]
  load_k(0);
  cp_commit();

  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; i++)
#pragma unroll
    for (int r = 0; r < 4; r++) o[i][r] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

  const uint32_t sK = sbase + L::K_OFF, sV = sbase + L::V_OFF;
  const float* skp = reinterpret_cast<const float*>(smem + L::SK_OFF);
  const float* svp = reinterpret_cast<const float*>(smem + L::SV_OFF);
  const float* sSQ0 = reinterpret_cast<const float*>(smem + L::SQ_OFF) + (wq + g) * NB;
  const float* sSQ1 = sSQ0 + 8 * NB;

  for (int j = 0; j < ntiles; j++) {
    // Wait for K[j] (and ensure V buffer from j-1 is done); start async V[j] load!
    cp_wait<0>();
    __syncthreads();
    load_v(j);
    cp_commit();

    // ---------------- Phase 1: S = Q K^T (overlapped with V[j] cp.async!)
    float s[NTK][4];
#pragma unroll
    for (int nt = 0; nt < NTK; nt++)
#pragma unroll
      for (int r = 0; r < 4; r++) s[nt][r] = 0.f;

#pragma unroll
    for (int bb = 0; bb < NB; bb++) {
      const float sq0 = sSQ0[bb], sq1 = sSQ1[bb];
      const float nq0 = sq0 * -MAGIC_F, nq1 = sq1 * -MAGIC_F;
      constexpr int QK_CH = 4;
#pragma unroll
      for (int nt0 = 0; nt0 < NTK; nt0 += QK_CH) {
        int dq[QK_CH][4];
#pragma unroll
        for (int kk = 0; kk < SPB; kk++) {
          const int ks = bb * SPB + kk;
          uint32_t kb[QK_CH][2];
#pragma unroll
          for (int q2 = 0; q2 < QK_CH / 2; q2++) {
            int r = (nt0 / 2 + q2) * 16 + b_row_l, c = ks * 2 + b_ch_l;
            ldsm_x4(kb[2 * q2][0], kb[2 * q2][1], kb[2 * q2 + 1][0], kb[2 * q2 + 1][1],
                    sK + r * D + ((c ^ (r & 7)) << 4));
          }
#pragma unroll
          for (int q = 0; q < QK_CH; q++) {
            if (kk == 0) mma_s8(dq[q], qf[ks], kb[q][0], kb[q][1], MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I);
            else mma_s8(dq[q], qf[ks], kb[q][0], kb[q][1], dq[q][0], dq[q][1], dq[q][2], dq[q][3]);
          }
        }
#pragma unroll
        for (int q = 0; q < QK_CH; q++) {
          const int nt = nt0 + q;
          float k0v = skp[(nt * 8 + 2 * t4) * NB + bb];
          float k1v = skp[(nt * 8 + 2 * t4 + 1) * NB + bb];
          if constexpr (NB == 1) {
            s[nt][0] = fmaf(__int_as_float(dq[q][0]), sq0, nq0) * k0v;
            s[nt][1] = fmaf(__int_as_float(dq[q][1]), sq0, nq0) * k1v;
            s[nt][2] = fmaf(__int_as_float(dq[q][2]), sq1, nq1) * k0v;
            s[nt][3] = fmaf(__int_as_float(dq[q][3]), sq1, nq1) * k1v;
          } else {
            s[nt][0] = fmaf(fmaf(__int_as_float(dq[q][0]), sq0, nq0), k0v, s[nt][0]);
            s[nt][1] = fmaf(fmaf(__int_as_float(dq[q][1]), sq0, nq0), k1v, s[nt][1]);
            s[nt][2] = fmaf(fmaf(__int_as_float(dq[q][2]), sq1, nq1), k0v, s[nt][2]);
            s[nt][3] = fmaf(fmaf(__int_as_float(dq[q][3]), sq1, nq1), k1v, s[nt][3]);
          }
        }
      }
    }

    // ---------------- Masking
    const int k0 = j * BKV;
    const bool need_mask = (k0 + BKV > N) || (CAUSAL && k0 + BKV - 1 > q0 + wq);
    if (need_mask) {
#pragma unroll
      for (int nt = 0; nt < NTK; nt++)
#pragma unroll
        for (int r = 0; r < 4; r++) {
          int key = k0 + nt * 8 + 2 * t4 + (r & 1), qr = (r < 2) ? rq0 : rq1;
          if (key >= N || (CAUSAL && key > qr)) s[nt][r] = -1e30f;
        }
    }

    // ---------------- Log2-domain Online Softmax + Direct P_u8 packing
    float tm0 = -1e30f, tm1 = -1e30f;
#pragma unroll
    for (int nt = 0; nt < NTK; nt++) {
      tm0 = fmaxf(tm0, fmaxf(s[nt][0], s[nt][1]));
      tm1 = fmaxf(tm1, fmaxf(s[nt][2], s[nt][3]));
    }
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

    const bool ok0 = tm0 > -1e20f, ok1 = tm1 > -1e20f;
    const float mx0 = fmaxf(m0, tm0), mx1 = fmaxf(m1, tm1);
    const float al0 = ok0 ? ex2(m0 - mx0) : 1.0f;
    const float al1 = ok1 ? ex2(m1 - mx1) : 1.0f;
    const float sp0 = ok0 ? (ex2(tm0 - mx0) * INV_255) : 0.f;
    const float sp1 = ok1 ? (ex2(tm1 - mx1) * INV_255) : 0.f;
    const float b0 = ok0 ? (tm0 - LOG2_255) : 0.f;
    const float b1 = ok1 ? (tm1 - LOG2_255) : 0.f;
    m0 = mx0;
    m1 = mx1;

    float ps0 = 0.f, ps1 = 0.f;
    uint32_t pf[KST][4];
#pragma unroll
    for (int st = 0; st < KST; st++) {
#pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        const int ja = 4 * st + 2 * hh, jb = ja + 1;
        float p0 = ex2(s[ja][0] - b0), p1 = ex2(s[ja][1] - b0);
        float p2 = ex2(s[jb][0] - b0), p3 = ex2(s[jb][1] - b0);
        float p4 = ex2(s[ja][2] - b1), p5 = ex2(s[ja][3] - b1);
        float p6 = ex2(s[jb][2] - b1), p7 = ex2(s[jb][3] - b1);
        ps0 += (p0 + p1) + (p2 + p3);
        ps1 += (p4 + p5) + (p6 + p7);
        uint32_t f0 = __float_as_uint(p0 + MAGIC_F), f1 = __float_as_uint(p1 + MAGIC_F);
        uint32_t f2 = __float_as_uint(p2 + MAGIC_F), f3 = __float_as_uint(p3 + MAGIC_F);
        uint32_t f4 = __float_as_uint(p4 + MAGIC_F), f5 = __float_as_uint(p5 + MAGIC_F);
        uint32_t f6 = __float_as_uint(p6 + MAGIC_F), f7 = __float_as_uint(p7 + MAGIC_F);
        pf[st][2 * hh] = __byte_perm(__byte_perm(f0, f1, 0x0040), __byte_perm(f2, f3, 0x0040), 0x5410);
        pf[st][2 * hh + 1] = __byte_perm(__byte_perm(f4, f5, 0x0040), __byte_perm(f6, f7, 0x0040), 0x5410);
      }
    }
    l0 = fmaf(l0, al0, ps0 * sp0);
    l1 = fmaf(l1, al1, ps1 * sp1);

    if (al0 != 1.0f) {
#pragma unroll
      for (int on = 0; on < 16; on++) {
        o[on][0] *= al0;
        o[on][1] *= al0;
      }
    }
    if (al1 != 1.0f) {
#pragma unroll
      for (int on = 0; on < 16; on++) {
        o[on][2] *= al1;
        o[on][3] *= al1;
      }
    }

    // Wait for V[j] (all warps finished reading K[j]); immediately prefetch K[j+1]!
    cp_wait<0>();
    __syncthreads();
    if (j + 1 < ntiles) {
      load_k(j + 1);
      cp_commit();
    }

    // ---------------- Phase 2: O += (P_u8 V_s8) * sp * sv (overlapped with K[j+1] cp.async!)
    const float np0 = sp0 * -MAGIC_F, np1 = sp1 * -MAGIC_F;
    if constexpr (BKQ == 128) {
      // Double-buffered dv[2][4][4]: overlaps PV rescale with u8.s8 IMMA (STACK=0 for Bk128!)
      int dv[2][4][4];
      auto rescale_pv = [&](int pgrp, const int (&d)[4][4]) {
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const int on = pgrp * 4 + q;
          float2 v2 = *reinterpret_cast<const float2*>(svp + on * 8 + 2 * t4);
          o[on][0] = fmaf(fmaf(__int_as_float(d[q][0]), sp0, np0), v2.x, o[on][0]);
          o[on][1] = fmaf(fmaf(__int_as_float(d[q][1]), sp0, np0), v2.y, o[on][1]);
          o[on][2] = fmaf(fmaf(__int_as_float(d[q][2]), sp1, np1), v2.x, o[on][2]);
          o[on][3] = fmaf(fmaf(__int_as_float(d[q][3]), sp1, np1), v2.y, o[on][3]);
        }
      };
#pragma unroll
      for (int grp = 0; grp <= 4; grp++) {
        if (grp < 4) {
#pragma unroll
          for (int st = 0; st < KST; st++) {
            uint32_t vb[4][2];
#pragma unroll
            for (int nt2 = 0; nt2 < 2; nt2++) {
              int r = grp * 32 + nt2 * 16 + b_row_l, c = st * 2 + b_ch_l;
              ldsm_x4(vb[2 * nt2][0], vb[2 * nt2][1], vb[2 * nt2 + 1][0], vb[2 * nt2 + 1][1],
                      sV + r * BKV + (vswz<VCH>(r, c) << 4));
            }
#pragma unroll
            for (int q = 0; q < 4; q++) {
              if (st == 0) mma_u8s8(dv[grp & 1][q], pf[0], vb[q][0], vb[q][1], MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I);
              else mma_u8s8(dv[grp & 1][q], pf[st], vb[q][0], vb[q][1], dv[grp & 1][q][0], dv[grp & 1][q][1],
                            dv[grp & 1][q][2], dv[grp & 1][q][3]);
            }
            if (grp > 0 && st == 0) rescale_pv(grp - 1, dv[(grp - 1) & 1]);
          }
        } else {
          rescale_pv(3, dv[1]);
        }
      }
    } else {
      // Single-buffered dv[4][4] for Bk32/Bk64: saves 16 regs -> eliminates register spills!
#pragma unroll
      for (int grp = 0; grp < 4; grp++) {
        int dv[4][4];
#pragma unroll
        for (int st = 0; st < KST; st++) {
          uint32_t vb[4][2];
#pragma unroll
          for (int nt2 = 0; nt2 < 2; nt2++) {
            int r = grp * 32 + nt2 * 16 + b_row_l, c = st * 2 + b_ch_l;
            ldsm_x4(vb[2 * nt2][0], vb[2 * nt2][1], vb[2 * nt2 + 1][0], vb[2 * nt2 + 1][1],
                    sV + r * BKV + (vswz<VCH>(r, c) << 4));
          }
#pragma unroll
          for (int q = 0; q < 4; q++) {
            if (st == 0) mma_u8s8(dv[q], pf[0], vb[q][0], vb[q][1], MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I);
            else mma_u8s8(dv[q], pf[st], vb[q][0], vb[q][1], dv[q][0], dv[q][1], dv[q][2], dv[q][3]);
          }
        }
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const int on = grp * 4 + q;
          float2 v2 = *reinterpret_cast<const float2*>(svp + on * 8 + 2 * t4);
          o[on][0] = fmaf(fmaf(__int_as_float(dv[q][0]), sp0, np0), v2.x, o[on][0]);
          o[on][1] = fmaf(fmaf(__int_as_float(dv[q][1]), sp0, np0), v2.y, o[on][1]);
          o[on][2] = fmaf(fmaf(__int_as_float(dv[q][2]), sp1, np1), v2.x, o[on][2]);
          o[on][3] = fmaf(fmaf(__int_as_float(dv[q][3]), sp1, np1), v2.y, o[on][3]);
        }
      }
    }
  }

  // ---------------- Epilogue
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const float inv0 = (l0 > 0.f) ? (1.f / l0) : 0.f, inv1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
  __nv_bfloat16* Og = O + bh * N * D;
#pragma unroll
  for (int on = 0; on < 16; on++) {
    int c = on * 8 + 2 * t4;
    if (rq0 < N)
      *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)rq0 * D + c) = __floats2bfloat162_rn(o[on][0] * inv0, o[on][1] * inv0);
    if (rq1 < N)
      *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)rq1 * D + c) = __floats2bfloat162_rn(o[on][2] * inv1, o[on][3] * inv1);
  }
}

}  // namespace za3

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>

std::vector<torch::Tensor> ziptc_attn_v3_quant(torch::Tensor q, torch::Tensor k, torch::Tensor v, int64_t bkq,
                                               bool smooth_k, double sm_scale) {
  TORCH_CHECK(q.dtype() == torch::kBFloat16 && q.size(3) == 128 && q.is_contiguous() && k.is_contiguous() && v.is_contiguous());
  constexpr int bkv = 128;
  const int B = q.size(0), H = q.size(1), N = q.size(2), Hkv = k.size(1);
  const int Np = (N + bkv - 1) / bkv * bkv, NB = 128 / bkq;
  auto o = q.options();
  auto q8 = torch::empty({B, H, N, 128}, o.dtype(torch::kInt8));
  auto sq = torch::empty({B, H, N, NB}, o.dtype(torch::kFloat32));
  auto k8 = torch::empty({B, Hkv, N, 128}, o.dtype(torch::kInt8));
  auto sk = torch::empty({B, Hkv, Np, NB}, o.dtype(torch::kFloat32));  // tail zeroed inside quant_qk_v3!
  auto vt = torch::empty({B, Hkv, Np / bkv, 128, bkv}, o.dtype(torch::kInt8));
  auto sv = torch::empty({B, Hkv, Np / bkv, 128}, o.dtype(torch::kFloat32));
  auto st = at::cuda::getCurrentCUDAStream();

  torch::Tensor km;
  const float* kmp = nullptr;
  if (smooth_k) {
    km = torch::empty({B * Hkv, 128}, o.dtype(torch::kFloat32));
    za3::k_mean_vec<<<B * Hkv, 256, 0, st>>>(reinterpret_cast<const uint4*>(k.data_ptr<at::BFloat16>()),
                                             km.data_ptr<float>(), N);
    kmp = km.data_ptr<float>();
  }
  const float k_extra = (float)(sm_scale * 1.4426950408889634);
  auto run_qk = [&](auto kern) {
    int th = 256;
    long nq = (long)B * H * N * 16, nk = (long)B * Hkv * Np * 16;
    kern<<<(unsigned)((nq + th - 1) / th), th, 0, st>>>(
        reinterpret_cast<const uint4*>(q.data_ptr<at::BFloat16>()), nullptr, N, N, q8.data_ptr<int8_t>(),
        sq.data_ptr<float>(), 1.f, B * H);
    kern<<<(unsigned)((nk + th - 1) / th), th, 0, st>>>(
        reinterpret_cast<const uint4*>(k.data_ptr<at::BFloat16>()), kmp, N, Np, k8.data_ptr<int8_t>(),
        sk.data_ptr<float>(), k_extra, B * Hkv);
  };
  if (bkq == 32) run_qk(za3::quant_qk_v3<32>);
  else if (bkq == 64) run_qk(za3::quant_qk_v3<64>);
  else run_qk(za3::quant_qk_v3<128>);

  dim3 vg(Np / bkv, B * Hkv);
  za3::quant_v_v3<128><<<vg, 128, 0, st>>>(reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()), N, Np,
                                           vt.data_ptr<int8_t>(), sv.data_ptr<float>());
  return {q8, sq, k8, sk, vt, sv};
}

template <int BQ, int BKQ, bool CAUSAL, int MIN_CTA>
static void launch_a3(const std::vector<torch::Tensor>& t, torch::Tensor& O, int H, int Hkv, int N) {
  constexpr int BKV = 128;
  const int B = O.size(0), Np = (N + BKV - 1) / BKV * BKV;
  constexpr int SM = za3::SmemV3<BQ, BKV, BKQ>::TOTAL;
  constexpr int TH = (BQ / 16) * 32;
  auto kern = za3::attn_v3_fwd<BQ, BKV, BKQ, CAUSAL, MIN_CTA>;
  static bool a[16] = {};
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev < 0 || dev >= 16 || !a[dev]) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
    if (dev >= 0 && dev < 16) a[dev] = true;
  }
  dim3 grid((N + BQ - 1) / BQ, H, B);
  kern<<<grid, TH, SM, at::cuda::getCurrentCUDAStream()>>>(
      t[0].data_ptr<int8_t>(), t[1].data_ptr<float>(), t[2].data_ptr<int8_t>(), t[3].data_ptr<float>(),
      t[4].data_ptr<int8_t>(), t[5].data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(O.data_ptr<at::BFloat16>()),
      H, Hkv, N, Np);
}

// cfg: 0 = BQ64/BKV128 Ping-Pong 2-CTA/SM (4w), 1 = BQ128/BKV128 Ping-Pong 1-CTA/SM (8w)
torch::Tensor ziptc_attn_v3_fwd(std::vector<torch::Tensor> t, int64_t H, int64_t Hkv, int64_t N, int64_t bkq,
                                bool causal, int64_t cfg) {
  const int B = t[0].size(0);
  auto O = torch::empty({B, H, N, 128}, t[0].options().dtype(torch::kBFloat16));
  auto go = [&](auto tag_causal) {
    constexpr bool C = decltype(tag_causal)::value;
    if (cfg == 0) {
      if (bkq == 32) launch_a3<64, 32, C, 2>(t, O, H, Hkv, N);
      else if (bkq == 64) launch_a3<64, 64, C, 2>(t, O, H, Hkv, N);
      else launch_a3<64, 128, C, 2>(t, O, H, Hkv, N);
    } else if (cfg == 1) {
      if (bkq == 32) launch_a3<128, 32, C, 1>(t, O, H, Hkv, N);
      else if (bkq == 64) launch_a3<128, 64, C, 1>(t, O, H, Hkv, N);
      else launch_a3<128, 128, C, 1>(t, O, H, Hkv, N);
    } else {
      TORCH_CHECK(false, "bad attn_v3 cfg");
    }
  };
  if (causal) go(std::true_type{});
  else go(std::false_type{});
  return O;
}

torch::Tensor ziptc_attn_v3(torch::Tensor q, torch::Tensor k, torch::Tensor v, int64_t bkq, bool causal,
                            bool smooth_k, int64_t cfg) {
  if (cfg < 0) cfg = 0;
  auto t = ziptc_attn_v3_quant(q, k, v, bkq, smooth_k, 1.0 / std::sqrt(128.0));
  return ziptc_attn_v3_fwd(t, q.size(1), k.size(1), q.size(2), bkq, causal, cfg);
}
