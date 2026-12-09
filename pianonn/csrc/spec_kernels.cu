// Fused kernels for the fast spectral loss (pianonn/spec_fast.py is the definition, pianonn/spec_cuda.py the caller).
//
// * synth: the spectrum of every column of a strike's partial over the bins its filters read. Per bin: the modes' closed
//   forms (onset with its 1 ms rise, key-up, the gate), the column mix, the path, the strike's phase.
// * gather: for each (column, filter) the bins times the filter's Gaussian, folded modulo the cells' rate, ready for an
//   inverse FFT.
// * accum: |z|^2 summed over the columns of one strike and filter, windowed, added into the flat grid.
// * pulses, edges: the far pairs and the ringing of the filters cut at 0 Hz.
// * weight, scatter, synth_adj, pulses_adj, edges_adj: their adjoints. With Y = G w |.|^2's factors x z, the loss moves by
//   2 Re sum conj(Y) dz = 2 Re sum conj(FFT Y) dZ = 2 Re sum conj(Xb) dX; nothing of the forward pass is stored, the
//   spectra are computed again.

#include "spec_kernels.h"
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

typedef float2 cf;
#define PI_D 3.14159265358979323846
#define TWO_PI_F 6.283185307179586f
#define RISE 24
constexpr int KM = 8;

__device__ __forceinline__ cf C(float a, float b) { return make_float2(a, b); }
__device__ __forceinline__ cf mul(cf a, cf b) { return C(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
__device__ __forceinline__ cf add(cf a, cf b) { return C(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ cf sub(cf a, cf b) { return C(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ cf scl(cf a, float s) { return C(a.x * s, a.y * s); }
__device__ __forceinline__ cf inv(cf a) { float d = 1.f / (a.x * a.x + a.y * a.y); return C(a.x * d, -a.y * d); }
// exp(a + ib) - 1
__device__ __forceinline__ cf expm1c(float ea1, float b) {
  float s, c;
  sincosf(0.5f * b, &s, &c);
  float cs = 1.f - 2.f * s * s;
  return C(ea1 * cs - 2.f * s * s, (ea1 + 1.f) * 2.f * s * c);
}
// exp(-2 pi i num / n)
__device__ __forceinline__ cf cis(long long num, long long n) {
  long long r = num % n;
  if (r < 0) r += n;
  float s, c;
  sincospif(-2.f * (float)((double)r / (double)n), &s, &c);
  return C(c, s);
}
// the onset's spectrum: (1 + q^RISE) sin^2(th / 2) q (1 + q) / ((1 - q)(1 - q e^{i th})(1 - q e^{-i th})), th = pi / RISE
__device__ __forceinline__ cf onset_spec(float ea1, float dw, cf q, cf Qf) {
  const float th = (float)(PI_D / RISE);
  const float s2 = 0.0042775693130947825f;  // sin(th / 2)^2
  cf q2 = mul(q, q), q4 = mul(q2, q2), q8 = mul(q4, q4), q16 = mul(q8, q8), q24 = mul(q8, q16);
  cf num = mul(mul(C(1.f + q24.x, q24.y), q), C(1.f + q.x, q.y));
  cf den = mul(expm1c(ea1, dw + th), expm1c(ea1, dw - th));
  return scl(mul(mul(num, Qf), inv(den)), s2);
}

struct SynthArgs {
  cf* X; const int* blocks; const int* ei; const long long* xoff; const float* fcen;
  const float* a; const double* w; const float* damp; const cf* L; const cf* evon; const cf* ever; const cf* evg; const cf* H;
  int nH; long long n; float sr; float whalf;
};
// e_int columns: 0 blo, 1 NB, 2 partial, 3 R, 4 K, 5 d_on (onset - frame start), 6 m_er, 7 m_gate, 8 gate kind (0 none, 1 Qf, 2 Qd,
// 3 the onset's ramp, 4 the ramp damped), 9 has key-up, 10 register, 11 taper, 12 first index of its mix matrix
constexpr int NEI = 13;

__global__ void k_synth(SynthArgs p) {
  int e = p.blocks[2 * blockIdx.x], i = p.blocks[2 * blockIdx.x + 1] + threadIdx.x;
  const int* ei = p.ei + (long long)NEI * e;
  int NB = ei[1];
  if (i >= NB) return;
  long long b = (long long)ei[0] + i;
  int R = ei[3], K = ei[4], pt = ei[2];
  cf* X = p.X + p.xoff[e] + i;
  if (b > p.n / 2) {
    for (int m = 0; m < R; m++) X[(long long)m * NB] = C(0.f, 0.f);
    return;
  }
  bool up = ei[9] != 0;
  int gk = ei[8];
  cf tu = up ? cis(b * ei[6], p.n) : C(0.f, 0.f);
  cf tg = gk ? cis(b * ei[7], p.n) : C(0.f, 0.f);
  float dmp = p.damp[pt];
  float ed1 = expm1f(-dmp);
  cf V[KM];
  double wb = 2.0 * PI_D * (double)b / (double)p.n;
  for (int j = 0; j < K; j++) {
    float a = p.a[(long long)e * KM + j];
    double d = p.w[(long long)e * KM + j] - wb;
    d -= 2.0 * PI_D * rint(d / (2.0 * PI_D));
    float dw = (float)d;
    float ea1 = expm1f(a);
    cf e1 = expm1c(ea1, dw);
    cf Qf = scl(inv(e1), -1.f);
    cf q = C(e1.x + 1.f, e1.y);
    cf A = onset_spec(ea1, dw, q, Qf);
    cf v = mul(p.evon[(long long)e * KM + j], A);
    cf Qd = C(0.f, 0.f);
    float ead1 = 0.f;
    if (up || gk == 2 || gk == 4) {
      ead1 = expm1f(a - dmp);
      Qd = scl(inv(expm1c(ead1, dw)), -1.f);
    }
    if (up) {
      cf D = scl(mul(mul(q, Qd), Qf), ed1);
      v = add(v, mul(mul(p.ever[(long long)e * KM + j], tu), D));
    }
    if (gk) {
      cf g = gk == 1 ? Qf : gk == 2 ? Qd : gk == 3 ? A : onset_spec(ead1, dw, scl(q, ed1 + 1.f), Qd);
      v = sub(v, mul(mul(p.evg[(long long)e * KM + j], tg), g));
    }
    V[j] = v;
  }
  cf ph = cis(b * ei[5], p.n);
  if (p.H) ph = mul(ph, p.H[(long long)ei[10] * p.nH + b]);
  if (ei[11]) {
    float x = fabsf((float)((double)b * p.sr / (double)p.n) - p.fcen[e]) / p.whalf;
    float u = fminf(fmaxf((x - 0.75f) * 4.f, 0.f), 1.f);
    ph = scl(ph, 0.5f + 0.5f * cospif(u));
  }
  const cf* L = p.L + (long long)ei[12] * KM * KM;
  for (int m = 0; m < R; m++) {
    cf x = C(0.f, 0.f);
    for (int j = 0; j < K; j++) x = add(x, mul(L[m * KM + j], V[j]));
    X[(long long)m * NB] = mul(x, ph);
  }
}

void spec_synth(Tensor X, Tensor blocks, Tensor e_int, Tensor e_xoff, Tensor e_fcen, Tensor modes_a, Tensor modes_w, Tensor damp, Tensor L,
                Tensor ev_on, Tensor ev_er, Tensor ev_g, Tensor H, int64_t n, double sr, double whalf) {
  SynthArgs p;
  p.X = (cf*)X.data_ptr(); p.blocks = blocks.data_ptr<int>(); p.ei = e_int.data_ptr<int>(); p.xoff = (const long long*)e_xoff.data_ptr();
  p.fcen = e_fcen.data_ptr<float>(); p.a = modes_a.data_ptr<float>(); p.w = modes_w.data_ptr<double>(); p.damp = damp.data_ptr<float>();
  p.L = (const cf*)L.data_ptr(); p.evon = (const cf*)ev_on.data_ptr(); p.ever = (const cf*)ev_er.data_ptr(); p.evg = (const cf*)ev_g.data_ptr();
  p.H = H.numel() ? (const cf*)H.data_ptr() : nullptr; p.nH = H.numel() ? (int)H.size(1) : 0; p.n = n; p.sr = (float)sr; p.whalf = (float)whalf;
  k_synth<<<(int)blocks.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(p);
}

// flt [rows, 3]: first bin's offset from the filter's centre (Hz), 1 / (2 sf^2), the support's half width
__global__ void k_gather(cf* Z, const cf* X, const long long* xs, const int* S, const float* flt, int L, float df, float der, long long tot) {
  long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= tot) return;
  long long r = id / L;
  int l = (int)(id - r * L);
  int s = S[r];
  const cf* x = X + xs[r];
  float d0 = flt[3 * r], g = flt[3 * r + 1], lim = flt[3 * r + 2];
  cf z = C(0.f, 0.f);
  for (int i = l; i < s; i += L) {
    float d = d0 + i * df;
    if (fabsf(d) <= lim) {
      float w = expf(-d * d * g);
      cf v = x[i];
      if (der != 0.f) {                       // d / d (the strike's time): x -i w, up to a constant per row, which |z|^2 does not see
        float u = w * der * (i - 0.5f * s);
        z.x += u * v.y;
        z.y -= u * v.x;
      } else {
        z.x += w * v.x;
        z.y += w * v.y;
      }
    }
  }
  Z[id] = z;
}

void spec_gather(Tensor Z, Tensor X, Tensor xstart, Tensor S, Tensor flt, int64_t L, double df, double der) {
  long long tot = xstart.numel() * L;
  k_gather<<<(int)((tot + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      (cf*)Z.data_ptr(), (const cf*)X.data_ptr(), (const long long*)xstart.data_ptr(), S.data_ptr<int>(), flt.data_ptr<float>(), (int)L, (float)df, (float)der, tot);
}

__device__ __forceinline__ float chi(float tau, float te0, float te1) {
  float u = fminf(fmaxf((tau - te0) / (te1 - te0), 0.f), 1.f);
  return 0.5f - 0.5f * cospif(u);
}

// seg_int [nseg, 3]: index into str_int, cells of the filter's row in the grid, coarse (the early frame's later start)
// str_int [.., 3]: frame start, onset, last sample after the onset that counts
__global__ void k_accum(float* acc, const cf* z, const cf* zd, const int* rp, const float* rs, const int* si, const long long* base, const int* st, int nseg, int L,
                        int hop, float fac, int mode, float sr, float te0, float te1, int pre_c, long long tot) {
  long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= tot) return;
  int s = (int)(id / L);
  int l = (int)(id - (long long)s * L);
  const int* t = st + 3 * si[3 * s];
  int cell = (t[0] >= 0 ? t[0] / hop : -((-t[0] + hop - 1) / hop)) + l;
  if (cell < 0 || cell >= si[3 * s + 1]) return;
  int tau = cell * hop - t[1];
  if (tau > t[2]) return;
  float w = fac;
  if (mode) {
    float x = chi(tau / sr, te0, te1);
    w *= mode == 2 ? x : 1.f - x;
    if (w == 0.f) return;
    if (mode == 1 && si[3 * s + 2] && tau < -pre_c) return;
  }
  float e = 0.f;
  for (int r = rp[s]; r < rp[s + 1]; r++) {
    cf v = z[(long long)r * L + l];
    if (zd) {
      cf u = zd[(long long)r * L + l];
      e += rs[r] * 2.f * (v.x * u.x + v.y * u.y);
    } else
      e += rs[r] * (v.x * v.x + v.y * v.y);
  }
  atomicAdd(acc + base[s] + cell, e * w);
}

void spec_accum(Tensor acc, Tensor z, Tensor rowptr, Tensor rscale, Tensor seg_int, Tensor seg_base, Tensor str_int, int64_t L, int64_t hop,
                double fac, int64_t mode, double sr, double te0, double te1, int64_t pre_c) {
  int nseg = (int)rowptr.numel() - 1;
  long long tot = (long long)nseg * L;
  k_accum<<<(int)((tot + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      acc.data_ptr<float>(), (const cf*)z.data_ptr(), nullptr, rowptr.data_ptr<int>(), rscale.data_ptr<float>(), seg_int.data_ptr<int>(),
      (const long long*)seg_base.data_ptr(), str_int.data_ptr<int>(), nseg, (int)L, (int)hop, (float)fac, (int)mode, (float)sr, (float)te0, (float)te1,
      (int)pre_c, tot);
}

// t0 [nev, ns] event times; wa, we, wl [nev, ns, nf] weights always / before TE / after TE
__global__ void k_pulses(float* acc, const float* tab, int nt, const int* t0, const int* on, const int* reg, const float* wa, const float* we, const float* wl,
                         const long long* base, int nev, int ns, int nf, int nc, int h, int q, int reach, int keep, int ncell, float sr, float te0, float te1,
                         long long stride, bool der) {
  long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long tot = (long long)nev * ns * nf * ncell;
  if (id >= tot) return;
  int k = (int)(id % ncell);
  long long r = id / ncell;
  float a = wa[r], b = we[r], c = wl[r];
  if (a == 0.f && b == 0.f && c == 0.f) return;
  int f = (int)(r % nf);
  int es = (int)(r / nf), s = es % ns;
  int t = t0[es] - reach;
  int c0 = (t >= 0 ? t / h : -((-t + h - 1) / h)) + 1;
  int cell = c0 + k;
  if (cell < 0 || cell >= nc) return;
  int i = cell * h - t0[es] + reach;
  if (i < 0 || i >= keep) return;
  int i0 = min(i / q, nt - 2);
  float fr = (float)(i - i0 * q) / q;
  const float* tb = tab + ((long long)reg[s] * nf + f) * nt + i0;
  float w = a;
  if (b != 0.f || c != 0.f) {
    float x = chi((cell * h - on[s]) / sr, te0, te1);
    w += b * (1.f - x) + c * x;
  }
  if (der) w *= -(tb[1] - tb[0]) / q;
  atomicAdd(acc + s * stride + base[f] + cell, w * expf(tb[0] * (1.f - fr) + tb[1] * fr));
}

void spec_pulses(Tensor acc, Tensor tab, Tensor t0, Tensor on, Tensor reg, Tensor wa, Tensor we, Tensor wl, Tensor base, int64_t nc, int64_t h, int64_t q,
                 int64_t reach, int64_t keep, int64_t ncell, double sr, double te0, double te1, int64_t stride, bool der) {
  int nev = (int)wa.size(0), ns = (int)wa.size(1), nf = (int)wa.size(2);
  long long tot = (long long)nev * ns * nf * ncell;
  k_pulses<<<(int)((tot + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      acc.data_ptr<float>(), tab.data_ptr<float>(), (int)tab.size(2), t0.data_ptr<int>(), on.data_ptr<int>(), reg.data_ptr<int>(), wa.data_ptr<float>(),
      we.data_ptr<float>(), wl.data_ptr<float>(), (const long long*)base.data_ptr(), nev, ns, nf, (int)nc, (int)h, (int)q, (int)reach, (int)keep, (int)ncell,
      (float)sr, (float)te0, (float)te1, stride, der);
}

__device__ __forceinline__ float ring(int t, int p, float h0, const float* tab, int nt, float l0, float dl) {
  if (tab && t < -200) {
    float x = fminf(fmaxf((logf((float)-t) - l0) / dl, 0.f), nt - 1.001f);
    int i = (int)x;
    const float* tb = tab + (p - 1) * nt + i;
    return tb[0] * (1.f - (x - i)) + tb[1] * (x - i);
  }
  float u = abs(t) < 200 ? 200.f : (float)t;
  return p == 1 ? h0 / u : h0 / (u * u);
}

// flt [nf, 5] int: hop, cells, kind of limits (0 wide, 1 narrow), cells per strike, samples before the onset; fbase [nf, 2] double: base, g0^2 / (2 pi)^2
// amp [ns, 7]: e11, e22, e12, m0, m1, d1, d2; times [ns, 4]: onset, on + rise / 2, key-up, the start's first sample
// lim [2, ns, 4]: the frames' limits: partials' lo, hi, the start's lo, hi; tab [R, 2, nt]
__global__ void k_edges(float* acc, const int* flt, const double* fb, const float* amp, const int* tm, const int* lim, const int* reg, const float* h0,
                        const float* tab, int nt, float l0, float dl, int ns, int fi, long long tot, long long stride, bool der) {
  long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= tot) return;
  const int* f = flt + 5 * fi;
  int h = f[0], nk = f[3];
  int s = (int)(id / nk), k = (int)(id % nk);
  const int* t = tm + 4 * s;
  int c = t[0] - f[4];
  int cell = (c >= 0 ? c / h : -((-c + h - 1) / h)) + k;
  if (cell < 0 || cell >= f[1]) return;
  int x = cell * h;
  const int* L = lim + 4 * (f[2] * ns + s);
  bool o1 = x < L[0] || x > L[1], o2 = x < L[2] || x > L[3];
  if (!o1 && !o2) return;
  const float* a = amp + 7 * s;
  const float* tb = tab ? tab + (long long)reg[s] * 2 * nt : nullptr;
  float H = h0[s];
  float r1 = ring(x - t[1], 1, H, tb, nt, l0, dl), r2 = ring(x - t[2], 1, H, tb, nt, l0, dl);
  float lev = 0.f;
  float q1 = der ? ring(x - t[1], 2, H, tb, nt, l0, dl) : 0.f, q2 = der ? ring(x - t[2], 2, H, tb, nt, l0, dl) : 0.f;
  if (o1) lev += der ? 2.f * (a[0] * r1 * q1 + a[1] * r2 * q2 + a[2] * (q1 * r2 + r1 * q2)) : fmaxf(a[0] * r1 * r1 + a[1] * r2 * r2 + 2.f * a[2] * r1 * r2, 0.f);
  if (o2) {
    float s2 = ring(x - t[3], 2, H, tb, nt, l0, dl);
    float v = a[3] * ring(x - t[3], 1, H, tb, nt, l0, dl) + a[4] * s2 + a[5] * r1 + a[6] * r2;
    lev += der ? 2.f * v * (a[3] * s2 + a[5] * q1 + a[6] * q2) : v * v;
  }
  atomicAdd(acc + s * stride + (long long)fb[2 * fi] + cell, lev * (float)fb[2 * fi + 1]);
}

void spec_edges(Tensor acc, Tensor flt, Tensor fbase, Tensor amp, Tensor times, Tensor lim, Tensor reg, Tensor h0, Tensor tab, double l0, double dl, int64_t stride, bool der) {
  int ns = (int)amp.size(0);
  Tensor fh = flt.cpu();
  for (int fi = 0; fi < flt.size(0); fi++) {
    long long tot = (long long)ns * fh.data_ptr<int>()[5 * fi + 3];
    k_edges<<<(int)((tot + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        acc.data_ptr<float>(), flt.data_ptr<int>(), fbase.data_ptr<double>(), amp.data_ptr<float>(), times.data_ptr<int>(), lim.data_ptr<int>(),
        reg.data_ptr<int>(), h0.data_ptr<float>(), tab.numel() ? tab.data_ptr<float>() : nullptr, tab.numel() ? (int)tab.size(2) : 0, (float)l0, (float)dl, ns, fi, tot, stride, der);
  }
}

// ---------------------------------------------------------------- adjoints

__global__ void k_weight(cf* z, const float* G, const int* rseg, const float* rs, const int* si, const long long* base, const int* st, int L, int hop,
                         float fac, int mode, float sr, float te0, float te1, int pre_c, long long tot) {
  long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= tot) return;
  long long r = id / L;
  int l = (int)(id - r * L);
  int s = rseg[r];
  const int* t = st + 3 * si[3 * s];
  int cell = (t[0] >= 0 ? t[0] / hop : -((-t[0] + hop - 1) / hop)) + l;
  int tau = cell * hop - t[1];
  float w = fac * rs[r];
  if (cell < 0 || cell >= si[3 * s + 1] || tau > t[2]) w = 0.f;
  else {
    if (mode) {
      float x = chi(tau / sr, te0, te1);
      w *= mode == 2 ? x : 1.f - x;
      if (mode == 1 && si[3 * s + 2] && tau < -pre_c) w = 0.f;
    }
    if (w != 0.f) w *= G[base[s] + cell];
  }
  z[id] = scl(z[id], w);
}

void spec_weight(Tensor z, Tensor G, Tensor rowseg, Tensor rscale, Tensor seg_int, Tensor seg_base, Tensor str_int, int64_t hop, double fac, int64_t mode,
                 double sr, double te0, double te1, int64_t pre_c) {
  long long tot = z.numel();
  k_weight<<<(int)((tot + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      (cf*)z.data_ptr(), G.data_ptr<float>(), rowseg.data_ptr<int>(), rscale.data_ptr<float>(), seg_int.data_ptr<int>(), (const long long*)seg_base.data_ptr(),
      str_int.data_ptr<int>(), (int)z.size(1), (int)hop, (float)fac, (int)mode, (float)sr, (float)te0, (float)te1, (int)pre_c, tot);
}

__global__ void k_scatter(cf* Xb, const cf* Y, const long long* xs, const int* S, const float* flt, int L, int Smax, float df, long long tot) {
  long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= tot) return;
  long long r = id / Smax;
  int i = (int)(id - r * Smax);
  if (i >= S[r]) return;
  float d = flt[3 * r] + i * df;
  if (fabsf(d) > flt[3 * r + 2]) return;
  float w = expf(-d * d * flt[3 * r + 1]);
  cf y = Y[r * L + i % L];
  float* o = (float*)(Xb + xs[r] + i);
  atomicAdd(o, w * y.x);
  atomicAdd(o + 1, w * y.y);
}

void spec_scatter(Tensor Xb, Tensor Y, Tensor xstart, Tensor S, Tensor flt, double df) {
  int Smax = S.max().item<int>();
  long long tot = xstart.numel() * (long long)Smax;
  k_scatter<<<(int)((tot + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      (cf*)Xb.data_ptr(), (const cf*)Y.data_ptr(), (const long long*)xstart.data_ptr(), S.data_ptr<int>(), flt.data_ptr<float>(), (int)Y.size(1), Smax, (float)df, tot);
}

// the derivative of onset_spec in x = lam - i w (q = e^x)
__device__ __forceinline__ cf onset_der(float ea1, float dw, cf q, cf Qf, cf A) {
  const float th = (float)(PI_D / RISE);
  const float s2 = 0.0042775693130947825f;
  cf q2 = mul(q, q), q4 = mul(q2, q2), q8 = mul(q4, q4), q16 = mul(q8, q8), q24 = mul(q8, q16);
  cf ep = expm1c(ea1, dw + th), em = expm1c(ea1, dw - th);          // q e^{+-i th} - 1
  cf iden = mul(Qf, inv(mul(ep, em)));
  cf q1 = C(1.f + q.x, q.y);
  cf n1 = scl(mul(mul(q24, q), q1), (float)RISE);
  cf n2 = mul(mul(C(1.f + q24.x, q24.y), q), C(1.f + 2.f * q.x, 2.f * q.y));
  cf t1 = scl(mul(add(n1, n2), iden), s2);
  // q / (1 - q) + sum over +- of q e^{+-} / (1 - q e^{+-}), with y / (1 - y) = -(1 + 1 / (y - 1))
  cf u = mul(q, Qf);
  cf ip = inv(ep), im = inv(em);
  u = C(u.x - 2.f - ip.x - im.x, u.y - ip.y - im.y);
  return add(t1, mul(A, u));
}

struct AdjArgs { SynthArgs p; const cf* Xb; const double* mon; double* gm; double* ge; };

// one entry's 256 bins per block; sums leave by warp. g_mode [E, KM, 2]: sum conj(Xb) dX / d lam_j; g_ent [E, 2]: Re and w Im of conj(Xb) X
__global__ void k_synth_adj(AdjArgs q_) {
  const SynthArgs& p = q_.p;
  int e = p.blocks[2 * blockIdx.x], i = p.blocks[2 * blockIdx.x + 1] + threadIdx.x;
  const int* ei = p.ei + (long long)NEI * e;
  int NB = ei[1], R = ei[3], K = ei[4], pt = ei[2];
  long long b = (long long)ei[0] + i;
  cf g[KM];
  for (int j = 0; j < KM; j++) g[j] = C(0.f, 0.f);
  float lv = 0.f, tm = 0.f;
  if (i < NB && b <= p.n / 2) {
    const cf* X = p.X + p.xoff[e] + i;
    const cf* Xb = q_.Xb + p.xoff[e] + i;
    const cf* L = p.L + (long long)ei[12] * KM * KM;
    double wb = 2.0 * PI_D * (double)b / (double)p.n;
    cf ph = cis(b * ei[5], p.n);
    if (p.H) ph = mul(ph, p.H[(long long)ei[10] * p.nH + b]);
    if (ei[11]) {
      float x = fabsf((float)((double)b * p.sr / (double)p.n) - p.fcen[e]) / p.whalf;
      float u = fminf(fmaxf((x - 0.75f) * 4.f, 0.f), 1.f);
      ph = scl(ph, 0.5f + 0.5f * cospif(u));
    }
    cf W[KM];                                             // sum over the columns of conj(Xb_m) L_mj
    for (int j = 0; j < K; j++) W[j] = C(0.f, 0.f);
    float im = 0.f;
    for (int m = 0; m < R; m++) {
      cf x = X[(long long)m * NB], y = Xb[(long long)m * NB];
      lv += x.x * y.x + x.y * y.y;
      im += y.x * x.y - y.y * x.x;
      cf yc = C(y.x, -y.y);
      for (int j = 0; j < K; j++) W[j] = add(W[j], mul(yc, L[m * KM + j]));
    }
    tm = im * (float)wb;
    bool up = ei[9] != 0;
    int gk = ei[8];
    cf tu = up ? cis(b * ei[6], p.n) : C(0.f, 0.f);
    cf tg = gk ? cis(b * ei[7], p.n) : C(0.f, 0.f);
    float dmp = p.damp[pt], ed1 = expm1f(-dmp);
    for (int j = 0; j < K; j++) {
      long long ej = (long long)e * KM + j;
      float a = p.a[ej];
      double d = p.w[ej] - wb;
      d -= 2.0 * PI_D * rint(d / (2.0 * PI_D));
      float dw = (float)d, ea1 = expm1f(a);
      cf e1 = expm1c(ea1, dw);
      cf Qf = scl(inv(e1), -1.f), q = C(e1.x + 1.f, e1.y);
      cf A = onset_spec(ea1, dw, q, Qf), dA = onset_der(ea1, dw, q, Qf, A);
      float m0 = (float)q_.mon[3 * e], m1 = (float)q_.mon[3 * e + 1], m2 = (float)q_.mon[3 * e + 2];
      cf v = mul(p.evon[ej], add(scl(A, m0), dA));
      cf Qd = C(0.f, 0.f), qd = scl(q, ed1 + 1.f);
      float ead1 = 0.f;
      if (up || gk == 2 || gk == 4) {
        ead1 = expm1f(a - dmp);
        Qd = scl(inv(expm1c(ead1, dw)), -1.f);
      }
      if (up) {
        cf D = scl(mul(mul(q, Qd), Qf), ed1);
        cf u = add(mul(q, Qf), mul(qd, Qd));              // D' = D (1 + q / (1 - q) + qd / (1 - qd))
        v = add(v, mul(mul(p.ever[ej], tu), mul(D, C(u.x + 1.f + m1, u.y))));
      }
      if (gk) {
        cf g0, dg;
        if (gk == 1) { g0 = Qf; dg = mul(q, mul(Qf, Qf)); }
        else if (gk == 2) { g0 = Qd; dg = mul(qd, mul(Qd, Qd)); }
        else if (gk == 3) { g0 = A; dg = dA; }
        else { g0 = onset_spec(ead1, dw, qd, Qd); dg = onset_der(ead1, dw, qd, Qd, g0); }
        v = sub(v, mul(mul(p.evg[ej], tg), add(scl(g0, m2), dg)));
      }
      g[j] = mul(mul(W[j], ph), v);
    }
  }
  // per warp
  #define WSUM(v) { float t_ = v; for (int o = 16; o > 0; o >>= 1) t_ += __shfl_down_sync(0xffffffffu, t_, o); v = t_; }
  WSUM(lv) WSUM(tm)
  for (int j = 0; j < K; j++) { WSUM(g[j].x) WSUM(g[j].y) }
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(q_.ge + 2 * (long long)e, (double)lv);
    atomicAdd(q_.ge + 2 * (long long)e + 1, (double)tm);
    for (int j = 0; j < K; j++) {
      atomicAdd(q_.gm + 2 * ((long long)e * KM + j), (double)g[j].x);
      atomicAdd(q_.gm + 2 * ((long long)e * KM + j) + 1, (double)g[j].y);
    }
  }
}

void spec_synth_adj(Tensor g_mode, Tensor g_ent, Tensor X, Tensor Xb, Tensor blocks, Tensor e_int, Tensor e_xoff, Tensor e_fcen, Tensor modes_a, Tensor modes_w,
                    Tensor damp, Tensor L, Tensor ev_on, Tensor ev_er, Tensor ev_g, Tensor m_on, Tensor H, int64_t n, double sr, double whalf) {
  AdjArgs q;
  SynthArgs& p = q.p;
  p.X = (cf*)X.data_ptr(); p.blocks = blocks.data_ptr<int>(); p.ei = e_int.data_ptr<int>(); p.xoff = (const long long*)e_xoff.data_ptr();
  p.fcen = e_fcen.data_ptr<float>(); p.a = modes_a.data_ptr<float>(); p.w = modes_w.data_ptr<double>(); p.damp = damp.data_ptr<float>();
  p.L = (const cf*)L.data_ptr(); p.evon = (const cf*)ev_on.data_ptr(); p.ever = (const cf*)ev_er.data_ptr(); p.evg = (const cf*)ev_g.data_ptr();
  p.H = H.numel() ? (const cf*)H.data_ptr() : nullptr; p.nH = H.numel() ? (int)H.size(1) : 0; p.n = n; p.sr = (float)sr; p.whalf = (float)whalf;
  q.Xb = (const cf*)Xb.data_ptr(); q.mon = m_on.data_ptr<double>(); q.gm = g_mode.data_ptr<double>(); q.ge = g_ent.data_ptr<double>();
  k_synth_adj<<<(int)blocks.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(q);
}

__global__ void k_pulses_adj(float* gw, double* gt, const float* G, const float* tab, int nt, const int* t0, const int* on, const int* reg, const float* wa, const float* we,
                             const float* wl, const long long* base, int nev, int ns, int nf, int nc, int h, int q, int reach, int keep, int ncell, float sr, float te0,
                             float te1) {
  // a block per 256 cells of one (event, strike, filter)
  int nb = (ncell + 255) / 256;
  long long r = blockIdx.x / nb;
  int k = (int)(blockIdx.x % nb) * 256 + threadIdx.x;
  int f = (int)(r % nf), es = (int)(r / nf), s = es % ns;
  float va = 0.f, ve = 0.f, vl = 0.f, vt = 0.f;
  int t = t0[es] - reach;
  int cell = (t >= 0 ? t / h : -((-t + h - 1) / h)) + 1 + k;
  int i = cell * h - t0[es] + reach;
  if (k < ncell && cell >= 0 && cell < nc && i >= 0 && i < keep) {
    int i0 = min(i / q, nt - 2);
    float fr = (float)(i - i0 * q) / q;
    const float* tb = tab + ((long long)reg[s] * nf + f) * nt + i0;
    float x = chi((cell * h - on[s]) / sr, te0, te1);
    float v = G[base[f] + cell] * expf(tb[0] * (1.f - fr) + tb[1] * fr);
    va = v; ve = v * (1.f - x); vl = v * x;
    vt = -v * (tb[1] - tb[0]) / q * (wa[r] + we[r] * (1.f - x) + wl[r] * x);
  }
  WSUM(va) WSUM(ve) WSUM(vl) WSUM(vt)
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(gw + r, va);
    atomicAdd(gw + (long long)nev * ns * nf + r, ve);
    atomicAdd(gw + 2LL * nev * ns * nf + r, vl);
    atomicAdd(gt + s, (double)vt);
  }
}

void spec_pulses_adj(Tensor g_w, Tensor g_t, Tensor G, Tensor tab, Tensor t0, Tensor on, Tensor reg, Tensor wa, Tensor we, Tensor wl, Tensor base, int64_t nc, int64_t h,
                     int64_t q, int64_t reach, int64_t keep, int64_t ncell, double sr, double te0, double te1) {
  int nev = (int)wa.size(0), ns = (int)wa.size(1), nf = (int)wa.size(2);
  long long blk = (long long)nev * ns * nf * ((ncell + 255) / 256);
  k_pulses_adj<<<(int)blk, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      g_w.data_ptr<float>(), g_t.data_ptr<double>(), G.data_ptr<float>(), tab.data_ptr<float>(), (int)tab.size(2), t0.data_ptr<int>(), on.data_ptr<int>(),
      reg.data_ptr<int>(), wa.data_ptr<float>(), we.data_ptr<float>(), wl.data_ptr<float>(), (const long long*)base.data_ptr(), nev, ns, nf, (int)nc, (int)h, (int)q,
      (int)reach, (int)keep, (int)ncell, (float)sr, (float)te0, (float)te1);
}

__global__ void k_edges_adj(double* ga, double* gt, const float* G, const int* flt, const double* fb, const float* amp, const int* tm, const int* lim, const int* reg,
                            const float* h0, const float* tab, int nt, float l0, float dl, int ns, int fi) {
  const int* f = flt + 5 * fi;
  int h = f[0], nk = f[3], nb = (nk + 255) / 256;
  int s = blockIdx.x / nb, k = (blockIdx.x % nb) * 256 + threadIdx.x;
  const int* t = tm + 4 * s;
  int c = t[0] - f[4];
  int cell = (c >= 0 ? c / h : -((-c + h - 1) / h)) + k;
  float g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (k < nk && cell >= 0 && cell < f[1]) {
    int x = cell * h;
    const int* L = lim + 4 * (f[2] * ns + s);
    bool o1 = x < L[0] || x > L[1], o2 = x < L[2] || x > L[3];
    if (o1 || o2) {
      const float* a = amp + 7 * s;
      const float* tb = tab ? tab + (long long)reg[s] * 2 * nt : nullptr;
      float H = h0[s], G_ = G[(long long)fb[2 * fi] + cell] * (float)fb[2 * fi + 1];
      float r1 = ring(x - t[1], 1, H, tb, nt, l0, dl), r2 = ring(x - t[2], 1, H, tb, nt, l0, dl);
      float q1 = ring(x - t[1], 2, H, tb, nt, l0, dl), q2 = ring(x - t[2], 2, H, tb, nt, l0, dl);   // d / d (event time)
      if (o1 && a[0] * r1 * r1 + a[1] * r2 * r2 + 2.f * a[2] * r1 * r2 > 0.f) {
        g[0] = G_ * r1 * r1; g[1] = G_ * r2 * r2; g[2] = G_ * 2.f * r1 * r2;
        g[7] += G_ * 2.f * (a[0] * r1 * q1 + a[1] * r2 * q2 + a[2] * (q1 * r2 + r1 * q2));
      }
      if (o2) {
        float s1 = ring(x - t[3], 1, H, tb, nt, l0, dl), s2 = ring(x - t[3], 2, H, tb, nt, l0, dl);
        float v = 2.f * G_ * (a[3] * s1 + a[4] * s2 + a[5] * r1 + a[6] * r2);
        g[3] = v * s1; g[4] = v * s2; g[5] = v * r1; g[6] = v * r2;
        g[7] += v * (a[3] * s2 + a[5] * q1 + a[6] * q2);
      }
    }
  }
  for (int j = 0; j < 8; j++) WSUM(g[j])
  if ((threadIdx.x & 31) == 0) {
    for (int j = 0; j < 7; j++) atomicAdd(ga + 7 * s + j, (double)g[j]);
    atomicAdd(gt + s, (double)g[7]);
  }
}

void spec_edges_adj(Tensor g_amp, Tensor g_t, Tensor G, Tensor flt, Tensor fbase, Tensor amp, Tensor times, Tensor lim, Tensor reg, Tensor h0, Tensor tab, double l0, double dl) {
  int ns = (int)amp.size(0);
  Tensor fh = flt.cpu();
  for (int fi = 0; fi < flt.size(0); fi++) {
    int nk = fh.data_ptr<int>()[5 * fi + 3];
    k_edges_adj<<<ns * ((nk + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        g_amp.data_ptr<double>(), g_t.data_ptr<double>(), G.data_ptr<float>(), flt.data_ptr<int>(), fbase.data_ptr<double>(), amp.data_ptr<float>(), times.data_ptr<int>(),
        lim.data_ptr<int>(), reg.data_ptr<int>(), h0.data_ptr<float>(), tab.numel() ? tab.data_ptr<float>() : nullptr, tab.numel() ? (int)tab.size(2) : 0, (float)l0,
        (float)dl, ns, fi);
  }
}

// ---------------------------------------------------------------- per strike: the strike-time search

void spec_accum_d(Tensor acc, Tensor z, Tensor zd, Tensor rowptr, Tensor rscale, Tensor seg_int, Tensor seg_base, Tensor str_int, int64_t L, int64_t hop,
                  double fac, int64_t mode, double sr, double te0, double te1, int64_t pre_c) {
  int nseg = (int)rowptr.numel() - 1;
  long long tot = (long long)nseg * L;
  k_accum<<<(int)((tot + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      acc.data_ptr<float>(), (const cf*)z.data_ptr(), (const cf*)zd.data_ptr(), rowptr.data_ptr<int>(), rscale.data_ptr<float>(), seg_int.data_ptr<int>(),
      (const long long*)seg_base.data_ptr(), str_int.data_ptr<int>(), nseg, (int)L, (int)hop, (float)fac, (int)mode, (float)sr, (float)te0, (float)te1,
      (int)pre_c, tot);
}

// a late grid (b, n numbers) joined by the cubic onto the cells (a, k per number) in every strike's row
__global__ void k_lift(float* acc, long long a, long long b, int n, int k, long long W, bool clamp, long long per, long long tot) {
  long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= tot) return;
  float* r = acc + id / per * W;
  int c = (int)(id % per), i = c / k;
  const float* x = r + b;
  float p0 = x[max(i - 1, 0)], p1 = x[i], p2 = x[min(i + 1, n - 1)], p3 = x[min(i + 2, n - 1)];
  if (p0 == 0.f && p1 == 0.f && p2 == 0.f && p3 == 0.f) return;
  float u = (float)(c % k) / k;
  float v = ((0.5f * (p3 - p0) + 1.5f * (p1 - p2)) * u + (p0 - 2.5f * p1 + 2.f * p2 - 0.5f * p3)) * u;
  v = (v + 0.5f * (p2 - p0)) * u + p1;
  r[a + c] += clamp ? fmaxf(v, 0.f) : v;
}

void spec_lift(Tensor acc, Tensor late, int64_t ns, int64_t W, int64_t k_late, bool clamp) {
  Tensor l = late.cpu();
  const long long* t = (const long long*)l.data_ptr();  // [.., 4]: cells' place, late grid's place, its length, cells per number
  for (int i = 0; i < l.size(0); i++, t += 4) {
    long long per = t[2] * t[3], tot = per * ns;
    k_lift<<<(int)((tot + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(acc.data_ptr<float>(), t[0], t[1], (int)t[2], (int)t[3], W, clamp, per, tot);
  }
}

__global__ void k_swap(double* out, const float* cur, const float* fresh, const float* E, const float* A, const float* wk, long long W, int n, int nb) {
  long long s = blockIdx.x / nb;
  int c = (int)(blockIdx.x % nb) * 256 + threadIdx.x;
  float v = 0.f;
  if (c < n && wk[c] > 0.f) {
    float a = cur[s * W + c], b = fresh[s * W + c];
    if (a != b) {
      float e = E[c] + (b - a), r = A[c] / e, r0 = A[c] / E[c];
      v = wk[c] * ((r - r0) + logf(e / E[c]));          // the change of r - log r - 1
    }
  }
  WSUM(v)
  if ((threadIdx.x & 31) == 0 && v != 0.f) atomicAdd(out + s, (double)v);
}

void spec_swap_loss(Tensor out, Tensor cur, Tensor fresh, Tensor E, Tensor A, Tensor wk, int64_t W) {
  int n = (int)wk.numel(), nb = (n + 255) / 256;
  k_swap<<<(int)(out.numel() * nb), 256, 0, at::cuda::getCurrentCUDAStream()>>>(out.data_ptr<double>(), cur.data_ptr<float>(), fresh.data_ptr<float>(), E.data_ptr<float>(),
                                                                                A.data_ptr<float>(), wk.data_ptr<float>(), W, n, nb);
}

__global__ void k_fisher(double* g, double* h, const float* D, const float* G, const float* Q, long long W, int n, int nb) {
  long long s = blockIdx.x / nb;
  int c = (int)(blockIdx.x % nb) * 256 + threadIdx.x;
  float a = 0.f, b = 0.f;
  if (c < n) {
    float d = D[s * W + c];
    a = d * G[c];
    b = d * d * Q[c];
  }
  WSUM(a) WSUM(b)
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(g + s, (double)a);
    atomicAdd(h + s, (double)b);
  }
}

void spec_fisher(Tensor g, Tensor h, Tensor D, Tensor G, Tensor Q, int64_t W) {
  int n = (int)G.numel(), nb = (n + 255) / 256;
  k_fisher<<<(int)(g.numel() * nb), 256, 0, at::cuda::getCurrentCUDAStream()>>>(g.data_ptr<double>(), h.data_ptr<double>(), D.data_ptr<float>(), G.data_ptr<float>(),
                                                                                Q.data_ptr<float>(), W, n, nb);
}
