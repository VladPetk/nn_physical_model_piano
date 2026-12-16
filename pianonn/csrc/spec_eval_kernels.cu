// The one evaluator's hot loop (pianonn/spec_eval.py, 2026-12-13): every cell's level from partials made of modes under a gain curve that is one
// exponential between knots, filtered by Gaussian filters in closed form (a "read" of the stretch the window sees, and the edges within EDGE_SD
// sd through the Faddeeva function). pianonn/spec_eval.contributions is the PyTorch definition; tests/test_spec_eval.py compares the two.
//
// A block is one unit: a run of BS cells of one filter for one strike; a thread is one cell. It sums the strike's partials as complex numbers
// (they have fixed phases against each other) and adds |z|^2 into the cell (strikes add as levels). The backward recomputes z, then takes each
// term's derivative by every number; the per-pair sums are gathered in shared memory and added to the gradients once per pair.
// Large phases (2 pi f t with t up to minutes) are reduced in double precision; the rest is single precision.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

#define BS 128
#define TWO_PI_F 6.283185307179586f
#define INV_SQRT_PI 0.5641895835477563f
#define SQRT2_F 1.4142135623730951f
#define MAXW 32

struct cf { float re, im; };
__device__ __forceinline__ cf mk(float a, float b) { cf r; r.re = a; r.im = b; return r; }
__device__ __forceinline__ cf add(cf a, cf b) { return mk(a.re + b.re, a.im + b.im); }
__device__ __forceinline__ cf sub(cf a, cf b) { return mk(a.re - b.re, a.im - b.im); }
__device__ __forceinline__ cf mul(cf a, cf b) { return mk(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re); }
__device__ __forceinline__ cf scl(cf a, float s) { return mk(a.re * s, a.im * s); }
__device__ __forceinline__ cf cdiv(cf a, cf b) { float d = b.re * b.re + b.im * b.im; return mk((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d); }
__device__ __forceinline__ cf polar(float m, float ph) { float s, c; sincosf(ph, &s, &c); return mk(m * c, m * s); }
// exp(i 2 pi frac(x)), x in double: the large phase reduced first
__device__ __forceinline__ float frac2pi(double x) { return TWO_PI_F * (float)(x - floor(x)); }

// Weideman's rational series for w(q), Im q >= 0: w = 2 p(Z) / (L - i q)^2 + 1 / (sqrt(pi) (L - i q)), Z = (L + i q) / (L - i q)
__device__ __forceinline__ cf faddeeva(cf q, const float* wco, int nw, float L) {
  if (q.re * q.re + q.im * q.im > 16.f) {
    // |q| > 4: Laplace's continued fraction to four levels, as one rational function (1.2e-5 relative at most; checked against scipy's wofz):
    // w = (i / sqrt(pi)) (4 q^4 - 18 q^2 + 8) / (4 q^5 - 20 q^3 + 15 q)
    const cf u = mul(q, q);
    const cf n = add(mul(u, add(scl(u, 4.f), mk(-18.f, 0.f))), mk(8.f, 0.f));
    const cf d = mul(q, add(mul(u, add(scl(u, 4.f), mk(-20.f, 0.f))), mk(15.f, 0.f)));
    const cf r = cdiv(n, d);
    if (!isfinite(r.re) || !isfinite(r.im)) {
      // |q| over about 4.5e3 (a steep gain in a long window, 2026-12-13): |d|^2 overflows in single precision. Only there: the series' first two
      // terms, w = (i / sqrt(pi)) (1 / q) (1 + 1 / (2 q^2)) (relative error under 1e-11 at such |q|)
      const cf iq = cdiv(mk(1.f, 0.f), q);
      const cf t = add(mk(1.f, 0.f), scl(mul(iq, iq), 0.5f));
      const cf v = mul(iq, t);
      return mk(-INV_SQRT_PI * v.im, INV_SQRT_PI * v.re);
    }
    return mk(-INV_SQRT_PI * r.im, INV_SQRT_PI * r.re);
  }
  cf iq = mk(-q.im, q.re);
  cf dd = mk(L - iq.re, -iq.im);
  cf Z = cdiv(mk(L + iq.re, iq.im), dd);
  cf p = mk(wco[0], 0.f);
  for (int k = 1; k < nw; ++k) p = add(mul(p, Z), mk(wco[k], 0.f));
  cf d2 = mul(dd, dd);
  return add(scl(cdiv(p, d2), 2.f), cdiv(mk(INV_SQRT_PI, 0.f), dd));
}

// dW/dq of W = w(q) (or -w(-q) below the real axis): -2 q W + 2i / sqrt(pi). Where |q| > 100 that difference cancels to a relative error near
// 1e-7 |q|^2 in single precision (a steep gain in a long window, 2026-12-13); there the series of both: -(i / sqrt(pi)) (1 / q^2) (1 + 3 / (2 q^2)).
__device__ __forceinline__ cf dfaddeeva(cf q, cf W) {
  if (q.re * q.re + q.im * q.im > 1e4f) {
    const cf iq = cdiv(mk(1.f, 0.f), q);
    const cf iq2 = mul(iq, iq);
    const cf s = mul(iq2, add(mk(1.f, 0.f), scl(iq2, 1.5f)));
    return mk(INV_SQRT_PI * s.im, -INV_SQRT_PI * s.re);
  }
  return add(scl(mul(q, W), -2.f), mk(0.f, 2.f * INV_SQRT_PI));
}

// the last knot index e with kt[e] <= u among kt[0..n-1] (-1 if none)
__device__ __forceinline__ int seg_of(const double* kt, int n, double u) {
  int lo = 0, hi = n;                       // first index with kt > u
  while (lo < hi) { int m = (lo + hi) >> 1; if (kt[m] <= u) lo = m + 1; else hi = m; }
  return lo - 1;
}

struct Args {
  const int *u_k0, *u_k1, *u_fi, *u_cb;
  const int *pr_p, *pr_c0, *pr_c1;
  const double* on; const int *nk, *nm;
  const float *are, *aim, *rate; const double* f; int M;
  const double* kt; const float *kl, *kr, *mur, *mui; int NK;
  const double* fc; const float* sd; const int* hop; const long long* base; const int* ncell;
  const float* wco; int nw; float L; float edge_sd; float inv_sr;
  const float* vb;      // [P, NK, M, 2] each knot's value of each mode without its amplitude (exp(kl - r t + i (kr + 2 pi f t))), or null
};

// the sum over modes and stretches of one partial at one cell (unscaled: z = sum / 2). With grad, the derivatives go into the shared sums.
template <bool GRAD>
__device__ __forceinline__ cf partial_z(const Args& A, int p, double tau, float sdv, double fcv, cf gT,
                                        float* s_mode, float* s_knot, int ebase) {
  const double* kt = A.kt + (long long)p * A.NK;
  const int nkp = A.nk[p], nmp = A.nm[p];
  const float s2 = sdv * sdv;
  int elo = seg_of(kt, nkp, tau - A.edge_sd * sdv);
  int ehi = seg_of(kt, nkp, tau + A.edge_sd * sdv);
  if (elo > nkp - 1) elo = nkp - 1;
  if (elo < 0) elo = 0;
  if (ehi > nkp - 1) ehi = nkp - 1;
  cf z = mk(0.f, 0.f);
  cf gc = mk(gT.re, -gT.im);                 // conj
  for (int e = elo; e <= ehi; ++e) {
    const bool last = (e == nkp - 1);
    const double lo = kt[e];
    const double hi = last ? 1e300 : kt[e + 1];
    if (!last && !(hi > lo)) continue;     // a stretch of no length gives nothing
    const long long ke = (long long)p * A.NK + e;
    const float mr = A.mur[ke], mi = A.mui[ke];
    const float kle = A.kl[ke], kre = A.kr[ke];
    const float tl = (float)(tau - lo);
    const float xlo = (float)(lo - tau);
    const bool nlo = fabsf(xlo) < A.edge_sd * sdv;
    const float xhi = last ? 1e30f : (float)(hi - tau);
    const bool nhi = !last && fabsf(xhi) < A.edge_sd * sdv;
    for (int j = 0; j < nmp; ++j) {
      const long long pj = (long long)p * A.M + j;
      const float r = A.rate[pj];
      const double fj = A.f[pj];
      const cf a = mk(A.are[pj], A.aim[pj]);
      const float bre = -r + mr;                                   // Re beta = Re kappa
      const float bim = TWO_PI_F * (float)(fj - fcv) + mi;         // Im beta
      // the read
      const double sh = tau + (double)(s2 * bre);
      if (sh >= lo && sh < hi) {
        const float exr = kle - r * (float)lo + bre * tl + 0.5f * s2 * (bre * bre - bim * bim);
        const float ph = kre + frac2pi(fj * tau) + mi * tl + s2 * bre * bim;
        const cf B = polar(expf(exr), ph);
        const cf T = mul(a, B);
        z = add(z, T);
        if (GRAD) {
          const cf U = mul(gc, B);
          atomicAdd(&s_mode[4 * j + 0], U.re);
          atomicAdd(&s_mode[4 * j + 1], -U.im);
          const cf gt = mul(gc, T);
          const cf D = mk((float)tau + s2 * bre, s2 * bim);         // d ex / d lam
          const cf gD = mul(gt, D);
          atomicAdd(&s_mode[4 * j + 2], -gD.re);
          atomicAdd(&s_mode[4 * j + 3], -TWO_PI_F * gD.im);
          const int q = e - ebase;
          atomicAdd(&s_knot[4 * q + 0], gt.re);
          atomicAdd(&s_knot[4 * q + 1], -gt.im);
          const cf gm = mul(gt, mk(tl + s2 * bre, s2 * bim));       // d ex / d mu
          atomicAdd(&s_knot[4 * q + 2], gm.re);
          atomicAdd(&s_knot[4 * q + 3], -gm.im);
        }
      }
      // the edges
      const float sgn = bre > 0.f ? -1.f : 1.f;
      for (int side = 0; side < 2; ++side) {
        if (side == 0 ? !nlo : !nhi) continue;
        const float x = side == 0 ? xlo : xhi;
        const double Ad = side == 0 ? lo : hi;
        const int g = side == 0 ? e : e + 1;
        const long long kg = (long long)p * A.NK + g;
        cf q = mk(sgn * s2 * bim / (sdv * SQRT2_F), sgn * (x - s2 * bre) / (sdv * SQRT2_F));
        const bool up = q.im >= 0.f;
        cf w = faddeeva(up ? q : mk(-q.re, -q.im), A.wco, A.nw, A.L);
        const cf W = up ? w : mk(-w.re, -w.im);
        const cf Vb = polar(expf(A.kl[kg] - r * (float)Ad), A.kr[kg] + frac2pi(fj * Ad));
        const float sd_ = (side == 0 ? 1.f : -1.f) * sgn * 0.5f * expf(-x * x / (2.f * s2));
        const cf K = polar(sd_, -frac2pi(fcv * (double)x));
        const cf Ea = mul(mul(Vb, K), W);
        const cf E = mul(a, Ea);
        z = add(z, E);
        if (GRAD) {
          const cf U = mul(gc, Ea);
          atomicAdd(&s_mode[4 * j + 0], U.re);
          atomicAdd(&s_mode[4 * j + 1], -U.im);
          const cf dW = dfaddeeva(q, W);
          const cf dq = mk(0.f, -sgn * sdv / SQRT2_F);                 // dq / dbeta
          const cf H = mul(mul(mul(a, mul(Vb, K)), dW), dq);          // dE / dbeta
          const cf dl = add(scl(E, (float)Ad), H);                     // dE / dlam
          const cf gl = mul(gc, dl);
          atomicAdd(&s_mode[4 * j + 2], -gl.re);
          atomicAdd(&s_mode[4 * j + 3], -TWO_PI_F * gl.im);
          const cf gh = mul(gc, H);
          const int qe = e - ebase;
          atomicAdd(&s_knot[4 * qe + 2], gh.re);
          atomicAdd(&s_knot[4 * qe + 3], -gh.im);
          const cf ge = mul(gc, E);
          const int qg = g - ebase;
          atomicAdd(&s_knot[4 * qg + 0], ge.re);
          atomicAdd(&s_knot[4 * qg + 1], -ge.im);
        }
      }
    }
  }
  return z;
}


#define MMAX 8
#define KC 4
// the derivatives of one partial's terms at one cell, summed into registers: macc[j][0..3] (d are, d aim, d rate, d f per mode),
// kacc[q][0..3] (d kl, d kr, d mu re, d mu im for knot kb + q); knots outside kb..kb+KC-1 go straight into the shared sums s_knot (index - e0).
__device__ __forceinline__ void partial_grad(const Args& A, int p, double tau, float sdv, double fcv, cf gT, float (&macc)[MMAX][4],
                                             float (&kacc)[KC][4], int kb, float* s_knot, int e0) {
  const double* kt = A.kt + (long long)p * A.NK;
  const int nkp = A.nk[p], nmp = A.nm[p];
  const float s2 = sdv * sdv;
  int elo = seg_of(kt, nkp, tau - A.edge_sd * sdv);
  int ehi = seg_of(kt, nkp, tau + A.edge_sd * sdv);
  if (elo > nkp - 1) elo = nkp - 1;
  if (elo < 0) elo = 0;
  if (ehi > nkp - 1) ehi = nkp - 1;
  const cf gc = mk(gT.re, -gT.im);
  for (int e = elo; e <= ehi; ++e) {
    const bool last = (e == nkp - 1);
    const double lo = kt[e];
    const double hi = last ? 1e300 : kt[e + 1];
    if (!last && !(hi > lo)) continue;
    const long long ke = (long long)p * A.NK + e;
    const float mr = A.mur[ke], mi = A.mui[ke];
    const float kle = A.kl[ke], kre = A.kr[ke];
    const float tl = (float)(tau - lo);
    const float xlo = (float)(lo - tau);
    const bool nlo = fabsf(xlo) < A.edge_sd * sdv;
    const float xhi = last ? 1e30f : (float)(hi - tau);
    const bool nhi = !last && fabsf(xhi) < A.edge_sd * sdv;
    float ke_kl = 0.f, ke_kr = 0.f, ke_mr = 0.f, ke_mi = 0.f;      // knot e: summed over the modes
    float k1_kl = 0.f, k1_kr = 0.f;                                  // knot e + 1 (the far edge's value)
#pragma unroll
    for (int j = 0; j < MMAX; ++j) {
      if (j >= nmp) break;
      const long long pj = (long long)p * A.M + j;
      const float r = A.rate[pj];
      const double fj = A.f[pj];
      const cf a = mk(A.are[pj], A.aim[pj]);
      const float bre = -r + mr;
      const float bim = TWO_PI_F * (float)(fj - fcv) + mi;
      const double sh = tau + (double)(s2 * bre);
      if (sh >= lo && sh < hi) {
        const float exr = kle - r * (float)lo + bre * tl + 0.5f * s2 * (bre * bre - bim * bim);
        const float ph = kre + frac2pi(fj * tau) + mi * tl + s2 * bre * bim;
        const cf B = polar(expf(exr), ph);
        const cf T = mul(a, B);
        const cf U = mul(gc, B);
        macc[j][0] += U.re;
        macc[j][1] -= U.im;
        const cf gt = mul(gc, T);
        const cf gD = mul(gt, mk((float)tau + s2 * bre, s2 * bim));
        macc[j][2] -= gD.re;
        macc[j][3] -= TWO_PI_F * gD.im;
        ke_kl += gt.re;
        ke_kr -= gt.im;
        const cf gm = mul(gt, mk(tl + s2 * bre, s2 * bim));
        ke_mr += gm.re;
        ke_mi -= gm.im;
      }
      const float sgn = bre > 0.f ? -1.f : 1.f;
      for (int side = 0; side < 2; ++side) {
        if (side == 0 ? !nlo : !nhi) continue;
        const float x = side == 0 ? xlo : xhi;
        const double Ad = side == 0 ? lo : hi;
        const long long kg = (long long)p * A.NK + e + side;
        cf q = mk(sgn * s2 * bim / (sdv * SQRT2_F), sgn * (x - s2 * bre) / (sdv * SQRT2_F));
        const bool up = q.im >= 0.f;
        cf w = faddeeva(up ? q : mk(-q.re, -q.im), A.wco, A.nw, A.L);
        const cf W = up ? w : mk(-w.re, -w.im);
        const cf Vb = polar(expf(A.kl[kg] - r * (float)Ad), A.kr[kg] + frac2pi(fj * Ad));
        const float sd_ = (side == 0 ? 1.f : -1.f) * sgn * 0.5f * expf(-x * x / (2.f * s2));
        const cf K = polar(sd_, -frac2pi(fcv * (double)x));
        const cf VK = mul(Vb, K);
        const cf Ea = mul(VK, W);
        const cf E = mul(a, Ea);
        const cf U = mul(gc, Ea);
        macc[j][0] += U.re;
        macc[j][1] -= U.im;
        const cf dW = dfaddeeva(q, W);
        const cf H = mul(mul(mul(a, VK), dW), mk(0.f, -sgn * sdv / SQRT2_F));
        const cf gl = mul(gc, add(scl(E, (float)Ad), H));
        macc[j][2] -= gl.re;
        macc[j][3] -= TWO_PI_F * gl.im;
        const cf gh = mul(gc, H);
        ke_mr += gh.re;
        ke_mi -= gh.im;
        const cf ge = mul(gc, E);
        if (side == 0) { ke_kl += ge.re; ke_kr -= ge.im; } else { k1_kl += ge.re; k1_kr -= ge.im; }
      }
    }
    // into the knot registers (or the shared sums when outside them)
    const int q0 = e - kb, q1 = e + 1 - kb;
    if (q0 >= 0 && q0 < KC) { kacc[q0][0] += ke_kl; kacc[q0][1] += ke_kr; kacc[q0][2] += ke_mr; kacc[q0][3] += ke_mi; }
    else { float* s = s_knot + 4 * (e - e0); atomicAdd(s, ke_kl); atomicAdd(s + 1, ke_kr); atomicAdd(s + 2, ke_mr); atomicAdd(s + 3, ke_mi); }
    if (k1_kl != 0.f || k1_kr != 0.f) {
      if (q1 >= 0 && q1 < KC) { kacc[q1][0] += k1_kl; kacc[q1][1] += k1_kr; }
      else { float* s = s_knot + 4 * (e + 1 - e0); atomicAdd(s, k1_kl); atomicAdd(s + 1, k1_kr); }
    }
  }
}

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__global__ void fwd_kernel(Args A, float* __restrict__ level) {
  __shared__ float wco[MAXW];
  if (threadIdx.x < A.nw) wco[threadIdx.x] = A.wco[threadIdx.x];
  __syncthreads();
  Args B = A;
  B.wco = wco;
  const int u = blockIdx.x;
  const int i = A.u_fi[u];
  const int c = A.u_cb[u] + threadIdx.x;
  if (c >= A.ncell[i]) return;
  const float sdv = A.sd[i];
  const double fcv = A.fc[i];
  const double tc = (double)c * A.hop[i] * (double)A.inv_sr;
  cf z = mk(0.f, 0.f);
  for (int k = A.u_k0[u]; k < A.u_k1[u]; ++k) {
    if (c < A.pr_c0[k] || c > A.pr_c1[k]) continue;
    const int p = A.pr_p[k];
    z = add(z, partial_z<false>(B, p, tc - A.on[p], sdv, fcv, mk(0.f, 0.f), nullptr, nullptr, 0));
  }
  atomicAdd(&level[A.base[i] + c], 0.25f * (z.re * z.re + z.im * z.im));
}

__global__ void bwd_kernel(Args A, const float* __restrict__ G, float* g_mode, float* g_knot) {
  extern __shared__ float sh[];
  float* wco = sh;                       // MAXW
  float* s_mode = sh + MAXW;             // 4 M
  float* s_knot = s_mode + 4 * A.M;      // 4 NK
  __shared__ int s_e0, s_e1;
  if (threadIdx.x < A.nw) wco[threadIdx.x] = A.wco[threadIdx.x];
  for (int q = threadIdx.x; q < 4 * (A.M + A.NK); q += blockDim.x) s_mode[q] = 0.f;
  __syncthreads();
  Args B = A;
  B.wco = wco;
  const int u = blockIdx.x;
  const int i = A.u_fi[u];
  const int c = A.u_cb[u] + threadIdx.x;
  const bool act = c < A.ncell[i];
  const float sdv = A.sd[i];
  const double fcv = A.fc[i];
  const double tc = (double)c * A.hop[i] * (double)A.inv_sr;
  const int lane = threadIdx.x & 31;
  cf z = mk(0.f, 0.f);
  if (act) {
    for (int k = A.u_k0[u]; k < A.u_k1[u]; ++k) {
      if (c < A.pr_c0[k] || c > A.pr_c1[k]) continue;
      const int p = A.pr_p[k];
      z = add(z, partial_z<false>(B, p, tc - A.on[p], sdv, fcv, mk(0.f, 0.f), nullptr, nullptr, 0));
    }
  }
  const float gl = act ? G[A.base[i] + c] : 0.f;
  const cf gT = mk(0.5f * gl * z.re, 0.5f * gl * z.im);   // G z, z = sum / 2
  const bool any = gT.re != 0.f || gT.im != 0.f;
  const double tc0 = (double)A.u_cb[u] * A.hop[i] * (double)A.inv_sr;
  const double tc1 = (double)(A.u_cb[u] + BS - 1) * A.hop[i] * (double)A.inv_sr;
  for (int k = A.u_k0[u]; k < A.u_k1[u]; ++k) {
    const int p = A.pr_p[k];
    if (threadIdx.x == 0) {
      const double* kt = A.kt + (long long)p * A.NK;
      int e0 = seg_of(kt, A.nk[p], tc0 - A.on[p] - A.edge_sd * sdv);
      int e1 = seg_of(kt, A.nk[p], tc1 - A.on[p] + A.edge_sd * sdv) + 1;
      if (e0 < 0) e0 = 0;
      if (e0 > A.nk[p] - 1) e0 = A.nk[p] - 1;
      if (e1 > A.nk[p] - 1) e1 = A.nk[p] - 1;
      s_e0 = e0; s_e1 = e1;
    }
    __syncthreads();
    const int e0 = s_e0;
    float macc[MMAX][4], kacc[KC][4];
#pragma unroll
    for (int j = 0; j < MMAX; ++j) { macc[j][0] = macc[j][1] = macc[j][2] = macc[j][3] = 0.f; }
#pragma unroll
    for (int q = 0; q < KC; ++q) { kacc[q][0] = kacc[q][1] = kacc[q][2] = kacc[q][3] = 0.f; }
    int kb = -1;
    if (act && any && c >= A.pr_c0[k] && c <= A.pr_c1[k]) {
      const double tau = tc - A.on[p];
      int elo = seg_of(A.kt + (long long)p * A.NK, A.nk[p], tau - A.edge_sd * sdv);
      if (elo > A.nk[p] - 1) elo = A.nk[p] - 1;
      if (elo < 0) elo = 0;
      kb = elo;
      partial_grad(B, p, tau, sdv, fcv, gT, macc, kacc, kb, s_knot, e0);
    }
    // the modes: a warp's sum, then one shared add per warp
    const int nm = A.nm[p];
#pragma unroll
    for (int j = 0; j < MMAX; ++j) {
      if (j < nm) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const float v = warp_sum(macc[j][t]);
          if (lane == 0 && v != 0.f) atomicAdd(&s_mode[4 * j + t], v);
        }
      }
    }
    // the knots: one warp's sum where its lanes start at the same knot, else lane by lane
    const int lead = __reduce_max_sync(0xffffffffu, kb);
    const bool same = __all_sync(0xffffffffu, kb == -1 || kb == lead);
    if (same) {
      if (lead >= 0) {
#pragma unroll
        for (int q = 0; q < KC; ++q) {
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            const float v = warp_sum(kacc[q][t]);
            if (lane == 0 && v != 0.f && lead + q - e0 < 4 * A.NK) atomicAdd(&s_knot[4 * (lead + q - e0) + t], v);
          }
        }
      }
    } else if (kb >= 0) {
#pragma unroll
      for (int q = 0; q < KC; ++q)
#pragma unroll
        for (int t = 0; t < 4; ++t)
          if (kacc[q][t] != 0.f) atomicAdd(&s_knot[4 * (kb + q - e0) + t], kacc[q][t]);
    }
    __syncthreads();
    for (int q = threadIdx.x; q < 4 * nm; q += blockDim.x) {
      const float v = s_mode[q];
      if (v != 0.f) { atomicAdd(&g_mode[((long long)p * A.M + (q >> 2)) * 4 + (q & 3)], v); s_mode[q] = 0.f; }
    }
    const int ne = s_e1 - e0 + 1;
    for (int q = threadIdx.x; q < 4 * ne; q += blockDim.x) {
      const float v = s_knot[q];
      if (v != 0.f) { atomicAdd(&g_knot[((long long)p * A.NK + e0 + (q >> 2)) * 4 + (q & 3)], v); s_knot[q] = 0.f; }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------- pair-major (v3): one block a run of BS cells of one pair; the strike's sum in a buffer
// pu_k [U]: the pair, pu_cs [U]: its first cell; pr_g [Np]: the pair's (strike, filter) group; g_off, g_c0 [Ng]: the group's place in the buffer and
// its first cell; Z [sum of the groups' cells] complex (re, im) float.
__global__ void fwd_pairs(Args A, const int* __restrict__ pu_k, const int* __restrict__ pu_cs, const int* __restrict__ pr_g,
                          const long long* __restrict__ g_off, const int* __restrict__ g_c0, float* __restrict__ Z) {
  __shared__ float wco[MAXW];
  if (threadIdx.x < A.nw) wco[threadIdx.x] = A.wco[threadIdx.x];
  __syncthreads();
  Args B = A;
  B.wco = wco;
  const int u = blockIdx.x;
  const int k = pu_k[u];
  const int c = pu_cs[u] + threadIdx.x;
  if (c > A.pr_c1[k]) return;
  const int p = A.pr_p[k];
  const int g = pr_g[k];
  const int i = A.u_fi[g];                          // the group's filter (u_fi indexed by group here)
  const double tc = (double)c * A.hop[i] * (double)A.inv_sr;
  const cf z = partial_z<false>(B, p, tc - A.on[p], A.sd[i], A.fc[i], mk(0.f, 0.f), nullptr, nullptr, 0);
  const long long o = 2 * (g_off[g] + (c - g_c0[g]));
  atomicAdd(&Z[o], z.re);
  atomicAdd(&Z[o + 1], z.im);
}

// per group cell: the level |Z / 2|^2 added into the grid (mode 0), or Z replaced by G Z / 2 (mode 1: the backward's weight)
__global__ void square_groups(Args A, const int* __restrict__ gu_g, const int* __restrict__ gu_cs, const int* __restrict__ g_n,
                              const long long* __restrict__ g_off, const int* __restrict__ g_c0, float* __restrict__ Z, float* __restrict__ level,
                              const float* __restrict__ G, int mode) {
  const int u = blockIdx.x;
  const int g = gu_g[u];
  const int j = gu_cs[u] + threadIdx.x;               // the cell's place in the group
  if (j >= g_n[g]) return;
  const int i = A.u_fi[g];
  const long long o = 2 * (g_off[g] + j);
  const long long cell = A.base[i] + g_c0[g] + j;
  const float zr = Z[o], zi = Z[o + 1];
  if (mode == 0) atomicAdd(&level[cell], 0.25f * (zr * zr + zi * zi));
  else { const float gl = 0.5f * G[cell]; Z[o] = gl * zr; Z[o + 1] = gl * zi; }
}

__global__ void bwd_pairs(Args A, const int* __restrict__ pu_k, const int* __restrict__ pu_cs, const int* __restrict__ pr_g,
                          const long long* __restrict__ g_off, const int* __restrict__ g_c0, const float* __restrict__ GT,
                          float* g_mode, float* g_knot) {
  extern __shared__ float sh[];
  float* wco = sh;                       // MAXW
  float* s_mode = sh + MAXW;             // 4 M
  float* s_knot = s_mode + 4 * A.M;      // 4 NK
  __shared__ int s_e0, s_e1;
  const int u = blockIdx.x;
  const int k = pu_k[u];
  const int p = A.pr_p[k];
  const int g = pr_g[k];
  const int i = A.u_fi[g];
  const float sdv = A.sd[i];
  const double fcv = A.fc[i];
  const int c = pu_cs[u] + threadIdx.x;
  const bool act = c <= A.pr_c1[k];
  if (threadIdx.x < A.nw) wco[threadIdx.x] = A.wco[threadIdx.x];
  if (threadIdx.x == 0) {
    const double* kt = A.kt + (long long)p * A.NK;
    const double t0 = (double)pu_cs[u] * A.hop[i] * (double)A.inv_sr - A.on[p];
    const double t1 = (double)(pu_cs[u] + BS - 1) * A.hop[i] * (double)A.inv_sr - A.on[p];
    int e0 = seg_of(kt, A.nk[p], t0 - A.edge_sd * sdv);
    int e1 = seg_of(kt, A.nk[p], t1 + A.edge_sd * sdv) + 1;
    if (e0 < 0) e0 = 0;
    if (e0 > A.nk[p] - 1) e0 = A.nk[p] - 1;
    if (e1 > A.nk[p] - 1) e1 = A.nk[p] - 1;
    s_e0 = e0; s_e1 = e1;
  }
  const int nm = A.nm[p];
  for (int q = threadIdx.x; q < 4 * (A.M + A.NK); q += blockDim.x) s_mode[q] = 0.f;
  __syncthreads();
  Args B = A;
  B.wco = wco;
  const int e0 = s_e0;
  const int lane = threadIdx.x & 31;
  float macc[MMAX][4], kacc[KC][4];
#pragma unroll
  for (int j = 0; j < MMAX; ++j) { macc[j][0] = macc[j][1] = macc[j][2] = macc[j][3] = 0.f; }
#pragma unroll
  for (int q = 0; q < KC; ++q) { kacc[q][0] = kacc[q][1] = kacc[q][2] = kacc[q][3] = 0.f; }
  int kb = -1;
  if (act) {
    const long long o = 2 * (g_off[g] + (c - g_c0[g]));
    const cf gT = mk(GT[o], GT[o + 1]);
    if (gT.re != 0.f || gT.im != 0.f) {
      const double tau = (double)c * A.hop[i] * (double)A.inv_sr - A.on[p];
      int elo = seg_of(A.kt + (long long)p * A.NK, A.nk[p], tau - A.edge_sd * sdv);
      if (elo > A.nk[p] - 1) elo = A.nk[p] - 1;
      if (elo < 0) elo = 0;
      kb = elo;
      partial_grad(B, p, tau, sdv, fcv, gT, macc, kacc, kb, s_knot, e0);
    }
  }
#pragma unroll
  for (int j = 0; j < MMAX; ++j) {
    if (j < nm) {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const float v = warp_sum(macc[j][t]);
        if (lane == 0 && v != 0.f) atomicAdd(&s_mode[4 * j + t], v);
      }
    }
  }
  const int lead = __reduce_max_sync(0xffffffffu, kb);
  const bool same = __all_sync(0xffffffffu, kb == -1 || kb == lead);
  if (same) {
    if (lead >= 0) {
#pragma unroll
      for (int q = 0; q < KC; ++q) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const float v = warp_sum(kacc[q][t]);
          if (lane == 0 && v != 0.f) atomicAdd(&s_knot[4 * (lead + q - e0) + t], v);
        }
      }
    }
  } else if (kb >= 0) {
#pragma unroll
    for (int q = 0; q < KC; ++q)
#pragma unroll
      for (int t = 0; t < 4; ++t)
        if (kacc[q][t] != 0.f) atomicAdd(&s_knot[4 * (kb + q - e0) + t], kacc[q][t]);
  }
  __syncthreads();
  for (int q = threadIdx.x; q < 4 * nm; q += blockDim.x) {
    const float v = s_mode[q];
    if (v != 0.f) atomicAdd(&g_mode[((long long)p * A.M + (q >> 2)) * 4 + (q & 3)], v);
  }
  const int ne = s_e1 - e0 + 1;
  for (int q = threadIdx.x; q < 4 * ne; q += blockDim.x) {
    const float v = s_knot[q];
    if (v != 0.f) atomicAdd(&g_knot[((long long)p * A.NK + e0 + (q >> 2)) * 4 + (q & 3)], v);
  }
}

// ---------------------------------------------------------------- v4: one thread a (cell, mode); a block 16 cells x 8 modes of one pair
#define CB 16
// one mode's terms (reads and edges) at one cell; with GRAD the derivatives: m4 (d are, d aim, d rate, d f of this mode) and the knots' sums
template <bool GRAD>
__device__ __forceinline__ cf mode_z(const Args& A, int p, int j, double tau, float sdv, double fcv, cf gT, float (&m4)[4],
                                     float (&kacc)[KC][4], int kb, float* s_knot, int e0) {
  const double* kt = A.kt + (long long)p * A.NK;
  const int nkp = A.nk[p];
  const float s2 = sdv * sdv;
  int elo = seg_of(kt, nkp, tau - A.edge_sd * sdv);
  int ehi = seg_of(kt, nkp, tau + A.edge_sd * sdv);
  if (elo > nkp - 1) elo = nkp - 1;
  if (elo < 0) elo = 0;
  if (ehi > nkp - 1) ehi = nkp - 1;
  const long long pj = (long long)p * A.M + j;
  const float r = A.rate[pj];
  const double fj = A.f[pj];
  const cf a = mk(A.are[pj], A.aim[pj]);
  const float dfc = TWO_PI_F * (float)(fj - fcv);
  const float phase_t = frac2pi(fj * tau);
  const cf gc = mk(gT.re, -gT.im);
  cf z = mk(0.f, 0.f);
  for (int e = elo; e <= ehi; ++e) {
    const bool last = (e == nkp - 1);
    const double lo = kt[e];
    const double hi = last ? 1e300 : kt[e + 1];
    if (!last && !(hi > lo)) continue;
    const long long ke = (long long)p * A.NK + e;
    const float mr = A.mur[ke], mi = A.mui[ke];
    const float bre = -r + mr;
    const float bim = dfc + mi;
    const float tl = (float)(tau - lo);
    float ke_kl = 0.f, ke_kr = 0.f, ke_mr = 0.f, ke_mi = 0.f, k1_kl = 0.f, k1_kr = 0.f;
    const double sh = tau + (double)(s2 * bre);
    if (sh >= lo && sh < hi) {
      const float exr = A.kl[ke] - r * (float)lo + bre * tl + 0.5f * s2 * (bre * bre - bim * bim);
      const float ph = A.kr[ke] + phase_t + mi * tl + s2 * bre * bim;
      const cf B = polar(expf(exr), ph);
      const cf T = mul(a, B);
      z = add(z, T);
      if (GRAD) {
        const cf U = mul(gc, B);
        m4[0] += U.re; m4[1] -= U.im;
        const cf gt = mul(gc, T);
        const cf gD = mul(gt, mk((float)tau + s2 * bre, s2 * bim));
        m4[2] -= gD.re; m4[3] -= TWO_PI_F * gD.im;
        ke_kl += gt.re; ke_kr -= gt.im;
        const cf gm = mul(gt, mk(tl + s2 * bre, s2 * bim));
        ke_mr += gm.re; ke_mi -= gm.im;
      }
    }
    const float sgn = bre > 0.f ? -1.f : 1.f;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      if (side == 1 && last) continue;
      const double Ad = side == 0 ? lo : hi;
      const float x = (float)(Ad - tau);
      if (!(fabsf(x) < A.edge_sd * sdv)) continue;
      const long long kg = ke + side;
      cf q = mk(sgn * s2 * bim / (sdv * SQRT2_F), sgn * (x - s2 * bre) / (sdv * SQRT2_F));
      const bool up = q.im >= 0.f;
      cf w = faddeeva(up ? q : mk(-q.re, -q.im), A.wco, A.nw, A.L);
      const cf W = up ? w : mk(-w.re, -w.im);
      cf Vb;
      if (A.vb) { const float* v = A.vb + (kg * A.M + j) * 2; Vb = mk(v[0], v[1]); }
      else Vb = polar(expf(A.kl[kg] - r * (float)Ad), A.kr[kg] + frac2pi(fj * Ad));
      const float sd_ = (side == 0 ? 1.f : -1.f) * sgn * 0.5f * expf(-x * x / (2.f * s2));
      const cf VK = mul(Vb, polar(sd_, -(TWO_PI_F * (float)fcv) * x));          // |x| < EDGE_SD s: under 240 rad, single precision
      const cf Ea = mul(VK, W);
      const cf E = mul(a, Ea);
      z = add(z, E);
      if (GRAD) {
        const cf U = mul(gc, Ea);
        m4[0] += U.re; m4[1] -= U.im;
        const cf dW = dfaddeeva(q, W);
        const cf H = mul(mul(mul(a, VK), dW), mk(0.f, -sgn * sdv / SQRT2_F));
        const cf gl = mul(gc, add(scl(E, (float)Ad), H));
        m4[2] -= gl.re; m4[3] -= TWO_PI_F * gl.im;
        const cf gh = mul(gc, H);
        ke_mr += gh.re; ke_mi -= gh.im;
        const cf ge = mul(gc, E);
        if (side == 0) { ke_kl += ge.re; ke_kr -= ge.im; } else { k1_kl += ge.re; k1_kr -= ge.im; }
      }
    }
    if (GRAD) {
      const int q0 = e - kb, q1 = e + 1 - kb;
      bool done0 = false, done1 = !(k1_kl != 0.f || k1_kr != 0.f);
#pragma unroll
      for (int qq = 0; qq < KC; ++qq) {             // compile-time indices: the sums stay in registers
        if (qq == q0) { kacc[qq][0] += ke_kl; kacc[qq][1] += ke_kr; kacc[qq][2] += ke_mr; kacc[qq][3] += ke_mi; done0 = true; }
        if (qq == q1 && !done1) { kacc[qq][0] += k1_kl; kacc[qq][1] += k1_kr; done1 = true; }
      }
      if (!done0 && (ke_kl != 0.f || ke_mr != 0.f || ke_mi != 0.f || ke_kr != 0.f)) {
        float* s_ = s_knot + 4 * (e - e0); atomicAdd(s_, ke_kl); atomicAdd(s_ + 1, ke_kr); atomicAdd(s_ + 2, ke_mr); atomicAdd(s_ + 3, ke_mi); }
      if (!done1) { float* s_ = s_knot + 4 * (e + 1 - e0); atomicAdd(s_, k1_kl); atomicAdd(s_ + 1, k1_kr); }
    }
  }
  return z;
}

// pv_k [U]: the pair, pv_cs [U]: its first cell (runs of CB cells)
__global__ void fwd_pm(Args A, const int* __restrict__ pv_k, const int* __restrict__ pv_cs, const int* __restrict__ pr_g,
                       const long long* __restrict__ g_off, const int* __restrict__ g_c0, float* __restrict__ Z) {
  __shared__ float wco[MAXW];
  if (threadIdx.x < A.nw) wco[threadIdx.x] = A.wco[threadIdx.x];
  __syncthreads();
  Args B = A;
  B.wco = wco;
  const int u = blockIdx.x;
  const int k = pv_k[u];
  const int j = threadIdx.x & 7;
  const int c = pv_cs[u] + (threadIdx.x >> 3);
  const int p = A.pr_p[k];
  const int g = pr_g[k];
  const int i = A.u_fi[g];
  const bool act = c <= A.pr_c1[k] && j < A.nm[p];
  cf z = mk(0.f, 0.f);
  float m4[4]; float kacc[KC][4];
  if (act) z = mode_z<false>(B, p, j, (double)c * A.hop[i] * (double)A.inv_sr - A.on[p], A.sd[i], A.fc[i], mk(0.f, 0.f), m4, kacc, 0, nullptr, 0);
#pragma unroll
  for (int o = 1; o < 8; o <<= 1) { z.re += __shfl_xor_sync(0xffffffffu, z.re, o); z.im += __shfl_xor_sync(0xffffffffu, z.im, o); }
  if (j == 0 && c <= A.pr_c1[k]) {
    const long long o = 2 * (g_off[g] + (c - g_c0[g]));
    atomicAdd(&Z[o], z.re);
    atomicAdd(&Z[o + 1], z.im);
  }
}

__global__ void bwd_pm(Args A, const int* __restrict__ pv_k, const int* __restrict__ pv_cs, const int* __restrict__ pr_g,
                       const long long* __restrict__ g_off, const int* __restrict__ g_c0, const float* __restrict__ GT,
                       float* g_mode, float* g_knot) {
  extern __shared__ float sh[];
  float* wco = sh;                       // MAXW
  float* s_mode = sh + MAXW;             // 4 x 8
  float* s_knot = s_mode + 32;           // 4 NK
  __shared__ int s_e0, s_e1;
  const int u = blockIdx.x;
  const int k = pv_k[u];
  const int p = A.pr_p[k];
  const int g = pr_g[k];
  const int i = A.u_fi[g];
  const float sdv = A.sd[i];
  const double fcv = A.fc[i];
  const int j = threadIdx.x & 7;
  const int c = pv_cs[u] + (threadIdx.x >> 3);
  const bool act = c <= A.pr_c1[k] && j < A.nm[p];
  if (threadIdx.x < A.nw) wco[threadIdx.x] = A.wco[threadIdx.x];
  if (threadIdx.x == 0) {
    const double* kt = A.kt + (long long)p * A.NK;
    const double t0 = (double)pv_cs[u] * A.hop[i] * (double)A.inv_sr - A.on[p];
    const double t1 = (double)(pv_cs[u] + CB - 1) * A.hop[i] * (double)A.inv_sr - A.on[p];
    int e0 = seg_of(kt, A.nk[p], t0 - A.edge_sd * sdv);
    int e1 = seg_of(kt, A.nk[p], t1 + A.edge_sd * sdv) + 1;
    if (e0 < 0) e0 = 0;
    if (e0 > A.nk[p] - 1) e0 = A.nk[p] - 1;
    if (e1 > A.nk[p] - 1) e1 = A.nk[p] - 1;
    s_e0 = e0; s_e1 = e1;
  }
  for (int q = threadIdx.x; q < 32 + 4 * A.NK; q += blockDim.x) s_mode[q] = 0.f;
  __syncthreads();
  Args B = A;
  B.wco = wco;
  const int e0 = s_e0;
  const int lane = threadIdx.x & 31;
  float m4[4] = {0.f, 0.f, 0.f, 0.f};
  float kacc[KC][4];
#pragma unroll
  for (int q = 0; q < KC; ++q) { kacc[q][0] = kacc[q][1] = kacc[q][2] = kacc[q][3] = 0.f; }
  int kb = -1;
  if (act) {
    const long long o = 2 * (g_off[g] + (c - g_c0[g]));
    const cf gT = mk(GT[o], GT[o + 1]);
    if (gT.re != 0.f || gT.im != 0.f) {
      const double tau = (double)c * A.hop[i] * (double)A.inv_sr - A.on[p];
      int elo = seg_of(A.kt + (long long)p * A.NK, A.nk[p], tau - A.edge_sd * sdv);
      if (elo > A.nk[p] - 1) elo = A.nk[p] - 1;
      if (elo < 0) elo = 0;
      kb = elo;
      mode_z<true>(B, p, j, tau, sdv, fcv, gT, m4, kacc, kb, s_knot, e0);
    }
  }
  // the mode's sums: the lanes of the same mode in a warp (stride 8), then one shared add per warp
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    float v = m4[t];
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    if (lane < 8 && v != 0.f) atomicAdd(&s_mode[4 * j + t], v);
  }
  const int lead = __reduce_max_sync(0xffffffffu, kb);
  const bool same = __all_sync(0xffffffffu, kb == -1 || kb == lead);
  if (same) {
    if (lead >= 0) {
#pragma unroll
      for (int q = 0; q < KC; ++q) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const float v = warp_sum(kacc[q][t]);
          if (lane == 0 && v != 0.f) atomicAdd(&s_knot[4 * (lead + q - e0) + t], v);
        }
      }
    }
  } else if (kb >= 0) {
#pragma unroll
    for (int q = 0; q < KC; ++q)
#pragma unroll
      for (int t = 0; t < 4; ++t)
        if (kacc[q][t] != 0.f) atomicAdd(&s_knot[4 * (kb + q - e0) + t], kacc[q][t]);
  }
  __syncthreads();
  const int nm = A.nm[p];
  for (int q = threadIdx.x; q < 4 * nm; q += blockDim.x) {
    const float v = s_mode[q];
    if (v != 0.f) atomicAdd(&g_mode[((long long)p * A.M + (q >> 2)) * 4 + (q & 3)], v);
  }
  const int ne = s_e1 - e0 + 1;
  for (int q = threadIdx.x; q < 4 * ne; q += blockDim.x) {
    const float v = s_knot[q];
    if (v != 0.f) atomicAdd(&g_knot[((long long)p * A.NK + e0 + (q >> 2)) * 4 + (q & 3)], v);
  }
}

// ---------------------------------------------------------------- v5: a thread a run of cells of one mode; a block 16 runs x 8 modes of one pair.
// Where no knot of the partial lies within EDGE_SD sd of the run, the run is one stretch's read: the first cell in full, the next ones by the
// recurrence R(t + hop) = R(t) exp(kappa hop) (one complex product). Elsewhere every cell in full (mode_z).
// rv_k [U] the pair, rv_cs [U] its first cell, rv_n [U] cells a run.
__device__ __forceinline__ bool simple_run(const Args& A, int p, double t0, double t1, float sdv, int& e) {
  const double* kt = A.kt + (long long)p * A.NK;
  const int nkp = A.nk[p];
  const int e0 = seg_of(kt, nkp, t0 - A.edge_sd * sdv);
  const int e1 = seg_of(kt, nkp, t1 + A.edge_sd * sdv);
  e = e0 < 0 ? 0 : (e0 > nkp - 1 ? nkp - 1 : e0);
  bool s = e0 >= 0 && (e0 == e1 || (e0 >= nkp - 1 && e1 >= nkp - 1));
  if (s) {
    // the read applies only where tau + s^2 Re kappa lies in the stretch (2026-12-14: a mode decaying fast against a narrow filter, s^2 r over its
    // distance from the stretch's start, has its read outside the stretch, and the read's exponent overflowed single precision). The test is made
    // for every mode of the partial, so that the pair's lanes take the same path.
    const long long ke = (long long)p * A.NK + e;
    const double lo = kt[e];
    const double hi = (e == nkp - 1) ? 1e300 : kt[e + 1];
    const double s2 = (double)sdv * (double)sdv;
    const int nmp = A.nm[p];
    for (int jj = 0; jj < nmp; ++jj) {
      const double bre = -(double)A.rate[(long long)p * A.M + jj] + (double)A.mur[ke];
      if (!(t0 + s2 * bre >= lo && t1 + s2 * bre < hi)) { s = false; break; }
    }
  }
  return s;
}

template <bool GRAD>
__device__ __forceinline__ void run_cells(const Args& A, int p, int j, bool act, int c0, int n, int i, int last_c, int lane8,
                                          const long long goff, const int gc0, float* Z, const float* GT,
                                          float (&m4)[4], float (&kacc)[KC][4], int& kb, float* s_knot, int e0b) {
  const float sdv = A.sd[i];
  const double fcv = A.fc[i];
  const double dt = (double)A.hop[i] * (double)A.inv_sr;
  const double on = A.on[p];
  const double t0 = (double)c0 * dt - on;
  const int nn = (c0 + n - 1 <= last_c) ? n : (last_c - c0 + 1);
  int e;
  const bool simple = simple_run(A, p, t0, t0 + (nn - 1) * dt, sdv, e);
  if (simple) {
    // one stretch's read throughout
    const long long ke = (long long)p * A.NK + e;
    const bool lastseg = (e == A.nk[p] - 1);
    const double lo = A.kt[ke];
    const double hi = lastseg ? 1e300 : A.kt[ke + 1];
    const long long pj = (long long)p * A.M + j;
    const float r = act ? A.rate[pj] : 0.f;
    const double fj = act ? A.f[pj] : 0.0;
    const cf a = act ? mk(A.are[pj], A.aim[pj]) : mk(0.f, 0.f);
    const float mr = A.mur[ke], mi = A.mui[ke];
    const float s2 = sdv * sdv;
    const float bre = -r + mr;
    const float bim = TWO_PI_F * (float)(fj - fcv) + mi;
    const bool ok = act && (hi > lo || lastseg);
    cf T = mk(0.f, 0.f), step = mk(1.f, 0.f), Bq = mk(0.f, 0.f);
    if (ok) {
      const float tl = (float)(t0 - lo);
      const float exr = A.kl[ke] - r * (float)lo + bre * tl + 0.5f * s2 * (bre * bre - bim * bim);
      const float ph = A.kr[ke] + frac2pi(fj * t0) + mi * tl + s2 * bre * bim;
      Bq = polar(expf(exr), ph);
      T = mul(a, Bq);
      step = polar(expf(bre * (float)dt), frac2pi(fj * dt) + mi * (float)dt);
    }
    if (GRAD) kb = (ok ? e : -1);
    float kl_ = 0.f, kr_ = 0.f, mur_ = 0.f, mui_ = 0.f;
    for (int q = 0; q < nn; ++q) {
      const int c = c0 + q;
      const double tau = t0 + q * dt;
      if (!GRAD) {
        cf z = T;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) { z.re += __shfl_xor_sync(0xffffffffu, z.re, o); z.im += __shfl_xor_sync(0xffffffffu, z.im, o); }
        if (lane8 == 0) { const long long o = 2 * (goff + (c - gc0)); atomicAdd(&Z[o], z.re); atomicAdd(&Z[o + 1], z.im); }
      } else if (ok) {
        const long long o = 2 * (goff + (c - gc0));
        const cf gT = mk(GT[o], GT[o + 1]);
        const cf gc = mk(gT.re, -gT.im);
        const cf U = mul(gc, Bq);
        m4[0] += U.re; m4[1] -= U.im;
        const cf gt = mul(gc, T);
        const cf gD = mul(gt, mk((float)tau + s2 * bre, s2 * bim));
        m4[2] -= gD.re; m4[3] -= TWO_PI_F * gD.im;
        kl_ += gt.re; kr_ -= gt.im;
        const cf gm = mul(gt, mk((float)(tau - lo) + s2 * bre, s2 * bim));
        mur_ += gm.re; mui_ -= gm.im;
      }
      T = mul(T, step);
      if (GRAD) Bq = mul(Bq, step);
    }
    if (GRAD && ok) { kacc[0][0] += kl_; kacc[0][1] += kr_; kacc[0][2] += mur_; kacc[0][3] += mui_; }
    return;
  }
  // every cell in full
  if (GRAD) {
    int elo = seg_of(A.kt + (long long)p * A.NK, A.nk[p], t0 - A.edge_sd * sdv);
    if (elo > A.nk[p] - 1) elo = A.nk[p] - 1;
    if (elo < 0) elo = 0;
    kb = act ? elo : -1;
  }
  for (int q = 0; q < nn; ++q) {
    const int c = c0 + q;
    const double tau = t0 + q * dt;
    if (!GRAD) {
      cf z = act ? mode_z<false>(A, p, j, tau, sdv, fcv, mk(0.f, 0.f), m4, kacc, 0, nullptr, 0) : mk(0.f, 0.f);
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) { z.re += __shfl_xor_sync(0xffffffffu, z.re, o); z.im += __shfl_xor_sync(0xffffffffu, z.im, o); }
      if (lane8 == 0) { const long long o = 2 * (goff + (c - gc0)); atomicAdd(&Z[o], z.re); atomicAdd(&Z[o + 1], z.im); }
    } else if (act) {
      const long long o = 2 * (goff + (c - gc0));
      const cf gT = mk(GT[o], GT[o + 1]);
      if (gT.re != 0.f || gT.im != 0.f) mode_z<true>(A, p, j, tau, sdv, fcv, gT, m4, kacc, kb, s_knot, e0b);
    }
  }
}

__global__ void fwd_runs(Args A, const int* __restrict__ rv_k, const int* __restrict__ rv_cs, const int* __restrict__ rv_n, const int* __restrict__ pr_g,
                         const long long* __restrict__ g_off, const int* __restrict__ g_c0, float* __restrict__ Z) {
  __shared__ float wco[MAXW];
  if (threadIdx.x < A.nw) wco[threadIdx.x] = A.wco[threadIdx.x];
  __syncthreads();
  Args B = A;
  B.wco = wco;
  const int u = blockIdx.x;
  const int k = rv_k[u];
  const int j = threadIdx.x & 7;
  const int n = rv_n[u];
  const int c0 = rv_cs[u] + (threadIdx.x >> 3) * n;
  const int last_c = A.pr_c1[k];
  if (rv_cs[u] + (threadIdx.x >> 3) * n > last_c) return;      // the whole run (all 8 modes) past the pair's end: uniform in the 8 lanes
  const int p = A.pr_p[k];
  const int g = pr_g[k];
  float m4[4]; float kacc[KC][4]; int kb;
  run_cells<false>(B, p, j, j < A.nm[p], c0, n, A.u_fi[g], last_c, j, g_off[g], g_c0[g], Z, nullptr, m4, kacc, kb, nullptr, 0);
}

__global__ void bwd_runs(Args A, const int* __restrict__ rv_k, const int* __restrict__ rv_cs, const int* __restrict__ rv_n, const int* __restrict__ pr_g,
                         const long long* __restrict__ g_off, const int* __restrict__ g_c0, const float* __restrict__ GT,
                         float* g_mode, float* g_knot) {
  extern __shared__ float sh[];
  float* wco = sh;
  float* s_mode = sh + MAXW;             // 4 x 8
  float* s_knot = s_mode + 32;           // 4 NK
  __shared__ int s_e0, s_e1;
  const int u = blockIdx.x;
  const int k = rv_k[u];
  const int p = A.pr_p[k];
  const int g = pr_g[k];
  const int i = A.u_fi[g];
  const float sdv = A.sd[i];
  const int n = rv_n[u];
  const int j = threadIdx.x & 7;
  const int c0 = rv_cs[u] + (threadIdx.x >> 3) * n;
  const int last_c = A.pr_c1[k];
  const bool inrun = c0 <= last_c;
  if (threadIdx.x < A.nw) wco[threadIdx.x] = A.wco[threadIdx.x];
  if (threadIdx.x == 0) {
    const double* kt = A.kt + (long long)p * A.NK;
    const double dt = (double)A.hop[i] * (double)A.inv_sr;
    const double t0 = (double)rv_cs[u] * dt - A.on[p];
    const double t1 = (double)(rv_cs[u] + 16 * n - 1) * dt - A.on[p];
    int e0 = seg_of(kt, A.nk[p], t0 - A.edge_sd * sdv);
    int e1 = seg_of(kt, A.nk[p], t1 + A.edge_sd * sdv) + 1;
    if (e0 < 0) e0 = 0;
    if (e0 > A.nk[p] - 1) e0 = A.nk[p] - 1;
    if (e1 > A.nk[p] - 1) e1 = A.nk[p] - 1;
    s_e0 = e0; s_e1 = e1;
  }
  for (int q = threadIdx.x; q < 32 + 4 * A.NK; q += blockDim.x) s_mode[q] = 0.f;
  __syncthreads();
  Args B = A;
  B.wco = wco;
  const int e0 = s_e0;
  const int lane = threadIdx.x & 31;
  float m4[4] = {0.f, 0.f, 0.f, 0.f};
  float kacc[KC][4];
#pragma unroll
  for (int q = 0; q < KC; ++q) { kacc[q][0] = kacc[q][1] = kacc[q][2] = kacc[q][3] = 0.f; }
  int kb = -1;
  if (inrun) run_cells<true>(B, p, j, j < A.nm[p], c0, n, i, last_c, j, g_off[g], g_c0[g], nullptr, GT, m4, kacc, kb, s_knot, e0);
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    float v = m4[t];
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    if (lane < 8 && v != 0.f) atomicAdd(&s_mode[4 * j + t], v);
  }
  const int lead = __reduce_max_sync(0xffffffffu, kb);
  const bool same = __all_sync(0xffffffffu, kb == -1 || kb == lead);
  if (same) {
    if (lead >= 0) {
#pragma unroll
      for (int q = 0; q < KC; ++q) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const float v = warp_sum(kacc[q][t]);
          if (lane == 0 && v != 0.f) atomicAdd(&s_knot[4 * (lead + q - e0) + t], v);
        }
      }
    }
  } else if (kb >= 0) {
#pragma unroll
    for (int q = 0; q < KC; ++q)
#pragma unroll
      for (int t = 0; t < 4; ++t)
        if (kacc[q][t] != 0.f) atomicAdd(&s_knot[4 * (kb + q - e0) + t], kacc[q][t]);
  }
  __syncthreads();
  const int nm = A.nm[p];
  for (int q = threadIdx.x; q < 4 * nm; q += blockDim.x) {
    const float v = s_mode[q];
    if (v != 0.f) atomicAdd(&g_mode[((long long)p * A.M + (q >> 2)) * 4 + (q & 3)], v);
  }
  const int ne = s_e1 - e0 + 1;
  for (int q = threadIdx.x; q < 4 * ne; q += blockDim.x) {
    const float v = s_knot[q];
    if (v != 0.f) atomicAdd(&g_knot[((long long)p * A.NK + e0 + (q >> 2)) * 4 + (q & 3)], v);
  }
}

static Args make_args(torch::Tensor u_k0, torch::Tensor u_k1, torch::Tensor u_fi, torch::Tensor u_cb, torch::Tensor pr_p, torch::Tensor pr_c0,
                      torch::Tensor pr_c1, torch::Tensor on, torch::Tensor nk, torch::Tensor nm, torch::Tensor are, torch::Tensor aim, torch::Tensor rate,
                      torch::Tensor f, torch::Tensor kt, torch::Tensor kl, torch::Tensor kr, torch::Tensor mur, torch::Tensor mui, torch::Tensor fc,
                      torch::Tensor sd, torch::Tensor hop, torch::Tensor base, torch::Tensor ncell, torch::Tensor wco, double L, double edge_sd, double sr) {
  Args A;
  A.u_k0 = u_k0.data_ptr<int>(); A.u_k1 = u_k1.data_ptr<int>(); A.u_fi = u_fi.data_ptr<int>(); A.u_cb = u_cb.data_ptr<int>();
  A.pr_p = pr_p.data_ptr<int>(); A.pr_c0 = pr_c0.data_ptr<int>(); A.pr_c1 = pr_c1.data_ptr<int>();
  A.on = on.data_ptr<double>(); A.nk = nk.data_ptr<int>(); A.nm = nm.data_ptr<int>();
  A.are = are.data_ptr<float>(); A.aim = aim.data_ptr<float>(); A.rate = rate.data_ptr<float>(); A.f = f.data_ptr<double>(); A.M = (int)are.size(1);
  A.kt = kt.data_ptr<double>(); A.kl = kl.data_ptr<float>(); A.kr = kr.data_ptr<float>(); A.mur = mur.data_ptr<float>(); A.mui = mui.data_ptr<float>();
  A.NK = (int)kt.size(1);
  A.fc = fc.data_ptr<double>(); A.sd = sd.data_ptr<float>(); A.hop = hop.data_ptr<int>(); A.base = base.data_ptr<long long>(); A.ncell = ncell.data_ptr<int>();
  A.wco = wco.data_ptr<float>(); A.nw = (int)wco.size(0); A.L = (float)L; A.edge_sd = (float)edge_sd; A.inv_sr = (float)(1.0 / sr);
  A.vb = nullptr;
  return A;
}

torch::Tensor eval_fwd(torch::Tensor u_k0, torch::Tensor u_k1, torch::Tensor u_fi, torch::Tensor u_cb, torch::Tensor pr_p, torch::Tensor pr_c0,
                       torch::Tensor pr_c1, torch::Tensor on, torch::Tensor nk, torch::Tensor nm, torch::Tensor are, torch::Tensor aim, torch::Tensor rate,
                       torch::Tensor f, torch::Tensor kt, torch::Tensor kl, torch::Tensor kr, torch::Tensor mur, torch::Tensor mui, torch::Tensor fc,
                       torch::Tensor sd, torch::Tensor hop, torch::Tensor base, torch::Tensor ncell, torch::Tensor wco, double L, double edge_sd, double sr,
                       int64_t ntot) {
  Args A = make_args(u_k0, u_k1, u_fi, u_cb, pr_p, pr_c0, pr_c1, on, nk, nm, are, aim, rate, f, kt, kl, kr, mur, mui, fc, sd, hop, base, ncell, wco, L, edge_sd, sr);
  TORCH_CHECK(A.nw <= MAXW, "too many Faddeeva terms");
  auto level = torch::zeros({ntot}, are.options());
  const int U = (int)u_k0.size(0);
  if (U > 0) fwd_kernel<<<U, BS>>>(A, level.data_ptr<float>());
  return level;
}

std::vector<torch::Tensor> eval_bwd(torch::Tensor u_k0, torch::Tensor u_k1, torch::Tensor u_fi, torch::Tensor u_cb, torch::Tensor pr_p, torch::Tensor pr_c0,
                                    torch::Tensor pr_c1, torch::Tensor on, torch::Tensor nk, torch::Tensor nm, torch::Tensor are, torch::Tensor aim, torch::Tensor rate,
                                    torch::Tensor f, torch::Tensor kt, torch::Tensor kl, torch::Tensor kr, torch::Tensor mur, torch::Tensor mui, torch::Tensor fc,
                                    torch::Tensor sd, torch::Tensor hop, torch::Tensor base, torch::Tensor ncell, torch::Tensor wco, double L, double edge_sd, double sr,
                                    torch::Tensor G) {
  Args A = make_args(u_k0, u_k1, u_fi, u_cb, pr_p, pr_c0, pr_c1, on, nk, nm, are, aim, rate, f, kt, kl, kr, mur, mui, fc, sd, hop, base, ncell, wco, L, edge_sd, sr);
  TORCH_CHECK(A.nw <= MAXW, "too many Faddeeva terms");
  auto g_mode = torch::zeros({are.size(0), A.M, 4}, are.options());     // d are, d aim, d rate, d f
  auto g_knot = torch::zeros({kt.size(0), A.NK, 4}, are.options());     // d kl, d kr, d mu re, d mu im
  const int U = (int)u_k0.size(0);
  const size_t shm = sizeof(float) * (MAXW + 4 * (A.M + A.NK));
  if (U > 0) {
    if (shm > 48 * 1024) cudaFuncSetAttribute(bwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm);
    bwd_kernel<<<U, BS, shm>>>(A, G.data_ptr<float>(), g_mode.data_ptr<float>(), g_knot.data_ptr<float>());
  }
  return {g_mode, g_knot};
}

// v3 entry points. Here u_k0 / u_k1 / u_cb are unused (pass empty), u_fi is the groups' filter.
std::vector<torch::Tensor> eval_fwd3(torch::Tensor pu_k, torch::Tensor pu_cs, torch::Tensor rv_n, torch::Tensor pr_g, torch::Tensor g_off, torch::Tensor g_c0, torch::Tensor g_n,
                                     torch::Tensor gu_g, torch::Tensor gu_cs, int64_t nz,
                                     torch::Tensor u_fi, torch::Tensor pr_p, torch::Tensor pr_c0, torch::Tensor pr_c1, torch::Tensor on, torch::Tensor nk,
                                     torch::Tensor nm, torch::Tensor are, torch::Tensor aim, torch::Tensor rate, torch::Tensor f, torch::Tensor kt, torch::Tensor kl,
                                     torch::Tensor kr, torch::Tensor mur, torch::Tensor mui, torch::Tensor fc, torch::Tensor sd, torch::Tensor hop, torch::Tensor base,
                                     torch::Tensor ncell, torch::Tensor wco, double L, double edge_sd, double sr, int64_t ntot, int64_t v4, torch::Tensor vb) {
  Args A = make_args(u_fi, u_fi, u_fi, u_fi, pr_p, pr_c0, pr_c1, on, nk, nm, are, aim, rate, f, kt, kl, kr, mur, mui, fc, sd, hop, base, ncell, wco, L, edge_sd, sr);
  if (vb.numel() > 0) A.vb = vb.data_ptr<float>();
  auto Z = torch::zeros({2 * nz}, are.options());
  auto level = torch::zeros({ntot}, are.options());
  const int U = (int)pu_k.size(0), GU = (int)gu_g.size(0);
  if (U > 0 && v4 == 2) fwd_runs<<<U, BS>>>(A, pu_k.data_ptr<int>(), pu_cs.data_ptr<int>(), rv_n.data_ptr<int>(), pr_g.data_ptr<int>(), g_off.data_ptr<long long>(), g_c0.data_ptr<int>(), Z.data_ptr<float>());
  if (U > 0 && v4 == 1) fwd_pm<<<U, BS>>>(A, pu_k.data_ptr<int>(), pu_cs.data_ptr<int>(), pr_g.data_ptr<int>(), g_off.data_ptr<long long>(), g_c0.data_ptr<int>(), Z.data_ptr<float>());
  if (U > 0 && !v4) fwd_pairs<<<U, BS>>>(A, pu_k.data_ptr<int>(), pu_cs.data_ptr<int>(), pr_g.data_ptr<int>(), g_off.data_ptr<long long>(), g_c0.data_ptr<int>(), Z.data_ptr<float>());
  if (GU > 0) square_groups<<<GU, BS>>>(A, gu_g.data_ptr<int>(), gu_cs.data_ptr<int>(), g_n.data_ptr<int>(), g_off.data_ptr<long long>(), g_c0.data_ptr<int>(),
                                        Z.data_ptr<float>(), level.data_ptr<float>(), nullptr, 0);
  return {level, Z};
}

std::vector<torch::Tensor> eval_bwd3(torch::Tensor pu_k, torch::Tensor pu_cs, torch::Tensor rv_n, torch::Tensor pr_g, torch::Tensor g_off, torch::Tensor g_c0, torch::Tensor g_n,
                                     torch::Tensor gu_g, torch::Tensor gu_cs, torch::Tensor Z,
                                     torch::Tensor u_fi, torch::Tensor pr_p, torch::Tensor pr_c0, torch::Tensor pr_c1, torch::Tensor on, torch::Tensor nk,
                                     torch::Tensor nm, torch::Tensor are, torch::Tensor aim, torch::Tensor rate, torch::Tensor f, torch::Tensor kt, torch::Tensor kl,
                                     torch::Tensor kr, torch::Tensor mur, torch::Tensor mui, torch::Tensor fc, torch::Tensor sd, torch::Tensor hop, torch::Tensor base,
                                     torch::Tensor ncell, torch::Tensor wco, double L, double edge_sd, double sr, torch::Tensor G, int64_t v4, torch::Tensor vb) {
  Args A = make_args(u_fi, u_fi, u_fi, u_fi, pr_p, pr_c0, pr_c1, on, nk, nm, are, aim, rate, f, kt, kl, kr, mur, mui, fc, sd, hop, base, ncell, wco, L, edge_sd, sr);
  if (vb.numel() > 0) A.vb = vb.data_ptr<float>();
  auto GT = Z.clone();
  const int U = (int)pu_k.size(0), GU = (int)gu_g.size(0);
  auto g_mode = torch::zeros({are.size(0), A.M, 4}, are.options());
  auto g_knot = torch::zeros({kt.size(0), A.NK, 4}, are.options());
  if (GU > 0) square_groups<<<GU, BS>>>(A, gu_g.data_ptr<int>(), gu_cs.data_ptr<int>(), g_n.data_ptr<int>(), g_off.data_ptr<long long>(), g_c0.data_ptr<int>(),
                                        GT.data_ptr<float>(), nullptr, G.data_ptr<float>(), 1);
  const size_t shm = sizeof(float) * (MAXW + 4 * (A.M + A.NK) + 32);
  if (U > 0 && v4 == 2) {
    if (shm > 48 * 1024) cudaFuncSetAttribute(bwd_runs, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm);
    bwd_runs<<<U, BS, shm>>>(A, pu_k.data_ptr<int>(), pu_cs.data_ptr<int>(), rv_n.data_ptr<int>(), pr_g.data_ptr<int>(), g_off.data_ptr<long long>(), g_c0.data_ptr<int>(),
                             GT.data_ptr<float>(), g_mode.data_ptr<float>(), g_knot.data_ptr<float>());
  }
  if (U > 0 && v4 == 1) {
    if (shm > 48 * 1024) cudaFuncSetAttribute(bwd_pm, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm);
    bwd_pm<<<U, BS, shm>>>(A, pu_k.data_ptr<int>(), pu_cs.data_ptr<int>(), pr_g.data_ptr<int>(), g_off.data_ptr<long long>(), g_c0.data_ptr<int>(),
                           GT.data_ptr<float>(), g_mode.data_ptr<float>(), g_knot.data_ptr<float>());
  }
  if (U > 0 && !v4) {
    if (shm > 48 * 1024) cudaFuncSetAttribute(bwd_pairs, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm);
    bwd_pairs<<<U, BS, shm>>>(A, pu_k.data_ptr<int>(), pu_cs.data_ptr<int>(), pr_g.data_ptr<int>(), g_off.data_ptr<long long>(), g_c0.data_ptr<int>(),
                              GT.data_ptr<float>(), g_mode.data_ptr<float>(), g_knot.data_ptr<float>());
  }
  return {g_mode, g_knot};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fwd", &eval_fwd, "every cell's level: the partials' terms summed per strike, |z|^2 added");
  m.def("bwd", &eval_bwd, "adjoint of fwd: per mode d are, d aim, d rate, d f; per knot d kl, d kr, d mu (re, im)");
  m.def("fwd3", &eval_fwd3, "pair-major: every pair's terms into its strike's buffer, then |z|^2 into the grid; returns (levels, the buffer)");
  m.def("bwd3", &eval_bwd3, "adjoint of fwd3");
}
