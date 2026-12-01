/* grown.c: the modal bank as a predictor in innovation form (docs/grown_synth.md), plain C, double precision.

   y_t = p_t + e_t,  p_t = sum_k x_k,t.  Each mode k keeps a state (x, u) (the real and imaginary part of a rotating
   complex amplitude) and follows the innovation:
       (x, u) <- (x, u) + g_k,t e_t ;  (x, u) <- r_k Rot(om_k) (x, u)
   The gains are a decoupled Kalman filter's. The active modes are partitioned into blocks; each block keeps the
   covariance P_b of its 2m real states, all blocks share the innovation variance
       F_t = R + sum_b h' P_b h          (h picks the x entries)
       g_b = P_b h / F_t ;  P_b <- P_b - (P_b h)(P_b h)' / F_t ;  P_b <- Phi_b P_b Phi_b' + q_t I
   The partition follows the schedule: modes of one cluster (close frequencies, any key) are always in one block, and
   while a group (key) is in its coupled phase (cpl, the first milliseconds after its strike) all its modes are. The
   blocks are the connected components; covariances between modes that leave a common block are dropped.
   P never reads the signal, so the gains depend on the schedule alone (the MIDI and the time). The process noise of
   mode k in frame f is q = Q[k] * w[grp[k], f] + qfl[k]: a burst at each strike of its group, and a floor.
   The covariance rotates with the design values (om_d, al_d), the states with (om, al): with the design frozen, the
   gradient in (om, al) goes through the state recursion only and modal_grad is exact.

   Optional per group and frame: act (0: the group's modes are zero and skipped), dmp (an added decay rate, times the
   mode's dk: the damper).
*/
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

typedef struct {
    int T, K, NC, NG, frame, NF;
    const int *cl;                      /* [K] cluster of each mode (0..NC-1) */
    const int *grp;                     /* [K] group (key) of each mode */
    const double *om, *al, *dk;         /* [K] state: rad/sample, nepers/sample, damper sensitivity */
    const double *om_d, *al_d, *dk_d;   /* [K] design values (the covariance's rotation and decay) */
    const double *Q, *qfl;              /* [K] burst variance scale, floor process noise per sample */
    const double *w;                    /* [NG*NF] burst weight per sample, by group and frame */
    const double *dmp;                  /* [NG*NF] or NULL */
    const unsigned char *act;           /* [NG*NF] or NULL */
    const unsigned char *cpl;           /* [NG*NF] or NULL: the group's modes are all coupled in this frame */
    double R;                           /* measurement noise variance */
    /* optional: the burst's covariance between the modes of one excitation cluster (a partial of a key). xc [K]: the
       cluster or -1; xpos [K]: the mode's place in it; xoff [NX], xsz [NX]: where the cluster's sz*sz pairs (a, b)
       start in QX. The burst adds w * [[a, b], [-b, a]] to the covariance of (mode i, mode j), i != j. The modes of
       an excitation cluster must share a cluster (cl). */
    const int *xc, *xpos, *xoff, *xsz;
    const double *QX;
    const double *Rf;                   /* [NF] or NULL: the measurement noise variance per frame (else R) */
    const int *ford;                    /* [K] or NULL: the modes in ascending design frequency */
    double ftol;                        /* active modes whose neighbours in frequency lie within ftol (rad/sample)
                                           share a block (with ford) */
    const double *gfl;                  /* [NF] or NULL: the floor's tracking gain per frame; replaces qfl by
                                           R (g^2 / 2 + 2 al_d g) */
} MP;

typedef struct {
    int nb, PS, cap;
    int *bstart, *bidx, *poff, *mblk, *mpos;
    double *P;
} Part;

typedef struct {
    Part cur, nxt;
    double *x, *u, *c, *s, *cd, *sd, *q, *wk, *co, *so, *cod, *sod, *gx, *gu, *t0, *t1, *t2, *t3;
    unsigned char *on;
    int *parent, *crep, *grep, *bid;
    long long work;                     /* sum over samples of the block sizes squared (a cost reading) */
    double Rcur;
} WS;

static int part_init(Part *p, int K) {
    memset(p, 0, sizeof(Part));
    p->bstart = (int *)calloc(K + 1, sizeof(int)); p->bidx = (int *)calloc(K, sizeof(int));
    p->poff = (int *)calloc(K + 1, sizeof(int)); p->mblk = (int *)malloc(K * sizeof(int));
    p->mpos = (int *)calloc(K, sizeof(int));
    p->cap = 4 * K > 64 ? 4 * K : 64;
    p->P = (double *)calloc(p->cap, sizeof(double));
    if (!p->bstart || !p->bidx || !p->poff || !p->mblk || !p->mpos || !p->P) return 1;
    memset(p->mblk, 0xff, K * sizeof(int));
    return 0;
}

static void part_free(Part *p) { free(p->bstart); free(p->bidx); free(p->poff); free(p->mblk); free(p->mpos); free(p->P); }

static int part_reserve(Part *p, int n) {
    if (n > p->cap) {
        double *q;
        int cap = n + n / 2;
        q = (double *)realloc(p->P, (size_t)cap * sizeof(double));
        if (!q) return 1;
        p->P = q; p->cap = cap;
    }
    return 0;
}

static int ws_init(const MP *M, WS *W) {
    int K = M->K, k;
    memset(W, 0, sizeof(WS));
    if (part_init(&W->cur, K) || part_init(&W->nxt, K)) return 1;
#define AL(name) W->name = (double *)calloc(K, sizeof(double)); if (!W->name) return 1;
    AL(x) AL(u) AL(c) AL(s) AL(cd) AL(sd) AL(q) AL(wk) AL(co) AL(so) AL(cod) AL(sod) AL(gx) AL(gu) AL(t0) AL(t1) AL(t2) AL(t3)
#undef AL
    W->on = (unsigned char *)calloc(K, 1);
    W->parent = (int *)malloc(K * sizeof(int)); W->bid = (int *)malloc(K * sizeof(int));
    W->crep = (int *)malloc((M->NC > 0 ? M->NC : 1) * sizeof(int)); W->grep = (int *)malloc((M->NG > 0 ? M->NG : 1) * sizeof(int));
    if (!W->on || !W->parent || !W->bid || !W->crep || !W->grep) return 1;
    for (k = 0; k < K; k++) {
        W->co[k] = cos(M->om[k]); W->so[k] = sin(M->om[k]);
        W->cod[k] = cos(M->om_d[k]); W->sod[k] = sin(M->om_d[k]);
    }
    return 0;
}

static void ws_free(WS *W) {
    part_free(&W->cur); part_free(&W->nxt);
    free(W->x); free(W->u); free(W->c); free(W->s); free(W->cd); free(W->sd); free(W->q); free(W->wk); free(W->co); free(W->so);
    free(W->cod); free(W->sod); free(W->gx); free(W->gu); free(W->t0); free(W->t1); free(W->t2); free(W->t3);
    free(W->on); free(W->parent); free(W->crep); free(W->grep); free(W->bid);
}

static int uf_find(int *parent, int k) {
    while (parent[k] != k) { parent[k] = parent[parent[k]]; k = parent[k]; }
    return k;
}

/* the coefficients of frame f (no side effects on the states) */
static void set_coef(const MP *M, WS *W, int f) {
    int k, NF = M->NF;
    if (f >= NF) f = NF - 1;
    W->Rcur = M->Rf ? M->Rf[f] : M->R;
    for (k = 0; k < M->K; k++) {
        int gi = M->grp[k] * NF + f;
        double d = M->dmp ? M->dmp[gi] : 0.0;
        double r = exp(-(M->al[k] + M->dk[k] * d)), rd = exp(-(M->al_d[k] + M->dk_d[k] * d));
        W->c[k] = r * W->co[k]; W->s[k] = r * W->so[k];
        W->cd[k] = rd * W->cod[k]; W->sd[k] = rd * W->sod[k];
        {
            double qf = M->gfl ? M->R * (0.5 * M->gfl[f] * M->gfl[f] + 2.0 * M->al_d[k] * M->gfl[f]) : M->qfl[k];
            W->q[k] = (M->act && !M->act[gi]) ? 0.0 : M->Q[k] * M->w[gi] + qf;
        }
        W->wk[k] = (M->act && !M->act[gi]) ? 0.0 : M->w[gi];
    }
}

static int flags_changed(const MP *M, int f) {
    int g, NF = M->NF;
    if (f <= 0 || f >= NF) return 0;
    for (g = 0; g < M->NG; g++) {
        if (M->act && (M->act[g * NF + f] != 0) != (M->act[g * NF + f - 1] != 0)) return 1;
        if (M->cpl && (M->cpl[g * NF + f] != 0) != (M->cpl[g * NF + f - 1] != 0)) return 1;
    }
    return 0;
}

/* the partition of frame f: activity, then the connected components; covariances carried over where two modes stay
   in one block */
static int repartition(const MP *M, WS *W, int f) {
    int K = M->K, NF = M->NF, k, b, i, j, nb = 0, PS = 0;
    Part *o = &W->cur, *n = &W->nxt, tmp;
    if (f >= NF) f = NF - 1;
    for (k = 0; k < K; k++) {
        unsigned char a = M->act ? (M->act[M->grp[k] * NF + f] ? 1 : 0) : 1;
        if (a != W->on[k]) { W->x[k] = 0.0; W->u[k] = 0.0; W->gx[k] = 0.0; W->gu[k] = 0.0; W->on[k] = a; if (a) o->mblk[k] = -1; }
        W->parent[k] = k; W->bid[k] = -1;
    }
    for (k = 0; k < M->NC; k++) W->crep[k] = -1;
    for (k = 0; k < M->NG; k++) W->grep[k] = -1;
    for (k = 0; k < K; k++) {
        int c, g, a, r;
        if (!W->on[k]) continue;
        c = M->cl[k]; g = M->grp[k];
        if (W->crep[c] < 0) W->crep[c] = k;
        else { a = uf_find(W->parent, k); r = uf_find(W->parent, W->crep[c]); if (a != r) W->parent[a] = r; }
        if (M->cpl && M->cpl[g * NF + f]) {
            if (W->grep[g] < 0) W->grep[g] = k;
            else { a = uf_find(W->parent, k); r = uf_find(W->parent, W->grep[g]); if (a != r) W->parent[a] = r; }
        }
    }
    if (M->ford && M->ftol > 0.0) {      /* chains of active modes close in frequency */
        int prev = -1, a, r;
        for (i = 0; i < K; i++) {
            k = M->ford[i];
            if (!W->on[k]) continue;
            if (prev >= 0 && M->om_d[k] - M->om_d[prev] < M->ftol) {
                a = uf_find(W->parent, k); r = uf_find(W->parent, prev); if (a != r) W->parent[a] = r;
            }
            prev = k;
        }
    }
    /* blocks in the order of their first mode; modes ascending within a block */
    for (k = 0; k < K; k++) {
        n->mblk[k] = -1;
        if (!W->on[k]) continue;
        i = uf_find(W->parent, k);
        if (W->bid[i] < 0) { W->bid[i] = nb; n->bstart[nb] = 0; nb++; }
        n->mblk[k] = W->bid[i];
        n->bstart[W->bid[i]]++;
    }
    for (b = 0, i = 0; b < nb; b++) { j = n->bstart[b]; n->bstart[b] = i; n->poff[b] = PS; PS += 4 * j * j; i += j; }
    n->bstart[nb] = i;
    for (k = 0; k < K; k++) {
        if (n->mblk[k] < 0) continue;
        b = n->mblk[k];
        n->mpos[k] = n->bstart[b + 1] - n->bstart[b];      /* placeholder, set below */
    }
    {   /* fill bidx */
        int *fill = W->bid;                                 /* reuse as per-block fill counters */
        for (b = 0; b < nb; b++) fill[b] = 0;
        for (k = 0; k < K; k++) {
            if (n->mblk[k] < 0) continue;
            b = n->mblk[k];
            n->mpos[k] = fill[b];
            n->bidx[n->bstart[b] + fill[b]] = k;
            fill[b]++;
        }
    }
    if (part_reserve(n, PS > 0 ? PS : 1)) return 1;
    memset(n->P, 0, (size_t)PS * sizeof(double));
    for (b = 0; b < nb; b++) {
        int m = n->bstart[b + 1] - n->bstart[b], nn = 2 * m;
        const int *idx = n->bidx + n->bstart[b];
        double *Pn = n->P + n->poff[b];
        for (i = 0; i < m; i++) {
            int ki = idx[i], ob = o->mblk[ki], no, pi;
            const double *Po;
            if (ob < 0) continue;
            no = 2 * (o->bstart[ob + 1] - o->bstart[ob]);
            Po = o->P + o->poff[ob];
            pi = o->mpos[ki];
            for (j = 0; j < m; j++) {
                int kj = idx[j], pj;
                if (o->mblk[kj] != ob) continue;
                pj = o->mpos[kj];
                Pn[(2 * i) * nn + 2 * j] = Po[(2 * pi) * no + 2 * pj];
                Pn[(2 * i) * nn + 2 * j + 1] = Po[(2 * pi) * no + 2 * pj + 1];
                Pn[(2 * i + 1) * nn + 2 * j] = Po[(2 * pi + 1) * no + 2 * pj];
                Pn[(2 * i + 1) * nn + 2 * j + 1] = Po[(2 * pi + 1) * no + 2 * pj + 1];
            }
        }
    }
    n->nb = nb; n->PS = PS;
    tmp = W->cur; W->cur = W->nxt; W->nxt = tmp;
    return 0;
}

static int frame_update(const MP *M, WS *W, int t) {
    int f = t / M->frame;
    if (t == 0 || flags_changed(M, f)) { if (repartition(M, W, f)) return 1; }
    set_coef(M, W, f);
    return 0;
}

/* one sample. freerun 0: in = y, returns e. freerun 1: in = e, returns y. Leaves the gains in W->gx, W->gu. */
static double step(const MP *M, WS *W, double in, int freerun, double *Fout) {
    const Part *p = &W->cur;
    int K = M->K, nb = p->nb, b, k, i, j;
    double pred = 0.0, F = W->Rcur, e, invF;
    for (k = 0; k < K; k++) pred += W->x[k];
    for (b = 0; b < nb; b++) {
        int m = p->bstart[b + 1] - p->bstart[b];
        const int *idx = p->bidx + p->bstart[b];
        const double *Pb = p->P + p->poff[b];
        if (m == 1) {
            k = idx[0];
            W->gx[k] = Pb[0]; W->gu[k] = Pb[1];
            F += Pb[0];
        } else {
            int n = 2 * m;
            for (i = 0; i < m; i++) {
                const double *r0 = Pb + (2 * i) * n, *r1 = r0 + n;
                double v0 = 0.0, v1 = 0.0;
                for (j = 0; j < m; j++) { v0 += r0[2 * j]; v1 += r1[2 * j]; }
                k = idx[i];
                W->gx[k] = v0; W->gu[k] = v1;
                F += v0;
            }
        }
    }
    e = freerun ? in : in - pred;
    invF = 1.0 / F;
    for (b = 0; b < nb; b++) {
        int m = p->bstart[b + 1] - p->bstart[b];
        const int *idx = p->bidx + p->bstart[b];
        double *Pb = p->P + p->poff[b];
        if (m == 1) {
            int k0 = idx[0];
            double v0 = W->gx[k0], v1 = W->gu[k0];
            double a = Pb[0] - v0 * v0 * invF, bb = Pb[1] - v0 * v1 * invF, cc = Pb[3] - v1 * v1 * invF;
            double cd = W->cd[k0], sd = W->sd[k0], c = W->c[k0], s = W->s[k0];
            double r00 = cd * a - sd * bb, r01 = cd * bb - sd * cc, r10 = sd * a + cd * bb, r11 = sd * bb + cd * cc;
            double xp, up;
            Pb[0] = r00 * cd - r01 * sd + W->q[k0];
            Pb[1] = Pb[2] = r00 * sd + r01 * cd;
            Pb[3] = r10 * sd + r11 * cd + W->q[k0];
            W->gx[k0] = v0 * invF; W->gu[k0] = v1 * invF;
            xp = W->x[k0] + W->gx[k0] * e; up = W->u[k0] + W->gu[k0] * e;
            W->x[k0] = c * xp - s * up; W->u[k0] = s * xp + c * up;
        } else {
            int n = 2 * m;
            double *tv0 = W->t0, *tv1 = W->t1, *tc = W->t2, *ts = W->t3;
            for (j = 0; j < m; j++) {
                k = idx[j];
                tv0[j] = W->gx[k] * invF; tv1[j] = W->gu[k] * invF; tc[j] = W->cd[k]; ts[j] = W->sd[k];
            }
            for (i = 0; i < m; i++) {
                int ki = idx[i];
                double vi0 = W->gx[ki], vi1 = W->gu[ki], ci = tc[i], si = ts[i];
                double *p0 = Pb + (2 * i) * n, *p1 = p0 + n;
                for (j = 0; j < m; j++) {
                    double a00 = p0[2 * j] - vi0 * tv0[j], a01 = p0[2 * j + 1] - vi0 * tv1[j];
                    double a10 = p1[2 * j] - vi1 * tv0[j], a11 = p1[2 * j + 1] - vi1 * tv1[j];
                    double r00 = ci * a00 - si * a10, r01 = ci * a01 - si * a11;
                    double r10 = si * a00 + ci * a10, r11 = si * a01 + ci * a11;
                    p0[2 * j] = r00 * tc[j] - r01 * ts[j]; p0[2 * j + 1] = r00 * ts[j] + r01 * tc[j];
                    p1[2 * j] = r10 * tc[j] - r11 * ts[j]; p1[2 * j + 1] = r10 * ts[j] + r11 * tc[j];
                }
                p0[2 * i] += W->q[ki];
                p1[2 * i + 1] += W->q[ki];
                if (M->QX && M->xc[ki] >= 0 && W->wk[ki] > 0.0) {
                    int xcl = M->xc[ki], sz = M->xsz[xcl];
                    const double *qx = M->QX + M->xoff[xcl] + (size_t)M->xpos[ki] * sz * 2;
                    double wq = W->wk[ki];
                    for (j = 0; j < m; j++) {
                        int kj = idx[j];
                        if (j == i || M->xc[kj] != xcl) continue;
                        p0[2 * j] += wq * qx[2 * M->xpos[kj]]; p0[2 * j + 1] += wq * qx[2 * M->xpos[kj] + 1];
                        p1[2 * j] -= wq * qx[2 * M->xpos[kj] + 1]; p1[2 * j + 1] += wq * qx[2 * M->xpos[kj]];
                    }
                }
            }
            for (i = 0; i < m; i++) {
                double xp, up;
                k = idx[i];
                W->gx[k] = tv0[i]; W->gu[k] = tv1[i];
                xp = W->x[k] + tv0[i] * e; up = W->u[k] + tv1[i] * e;
                W->x[k] = W->c[k] * xp - W->s[k] * up; W->u[k] = W->s[k] * xp + W->c[k] * up;
            }
            W->work += (long long)m * m;
        }
    }
    if (Fout) *Fout = F;
    return freerun ? pred + e : e;
}

/* The filter over a clip. freerun 0: in = y, out = e (teacher forced). freerun 1: in = e, out = y.
   Fout [T] or NULL: the predicted innovation variance. snap [NS*2K] or NULL: the states (x then u) at the start of
   the samples snap_t (ascending). gsnap [NS*2K] or NULL: the gains used at those samples. work or NULL: the sum over
   samples of the squared sizes of the blocks larger than one mode. */
API int modal_run(const MP *M, const double *in, int freerun, double *out, double *Fout, int NS, const int *snap_t,
                  double *snap, double *gsnap, double *work) {
    WS W;
    int t, is = 0, K = M->K;
    if (ws_init(M, &W)) { ws_free(&W); return 1; }
    for (t = 0; t < M->T; t++) {
        double F;
        if (t % M->frame == 0 && frame_update(M, &W, t)) { ws_free(&W); return 1; }
        if (snap && is < NS && snap_t[is] == t) {
            memcpy(snap + (size_t)is * 2 * K, W.x, K * sizeof(double));
            memcpy(snap + (size_t)is * 2 * K + K, W.u, K * sizeof(double));
        }
        out[t] = step(M, &W, in[t], freerun, &F);
        if (Fout) Fout[t] = F;
        if (is < NS && snap_t[is] == t) {
            if (gsnap) {
                memcpy(gsnap + (size_t)is * 2 * K, W.gx, K * sizeof(double));
                memcpy(gsnap + (size_t)is * 2 * K + K, W.gu, K * sizeof(double));
            }
            is++;
        }
    }
    if (work) *work = (double)W.work;
    ws_free(&W);
    return 0;
}

typedef struct {
    double *d;          /* x [K], u [K], P [PS] */
    int *n;             /* nb, PS, bstart [K+1], bidx [K], poff [K+1], mblk [K], mpos [K] */
    unsigned char *on;  /* [K] */
} Ck;

static int ck_save(const WS *W, int K, Ck *c) {
    const Part *p = &W->cur;
    c->d = (double *)malloc((size_t)(2 * K + p->PS + 1) * sizeof(double));
    c->n = (int *)malloc((size_t)(2 + 5 * K + 2) * sizeof(int));
    c->on = (unsigned char *)malloc(K);
    if (!c->d || !c->n || !c->on) return 1;
    memcpy(c->d, W->x, K * sizeof(double)); memcpy(c->d + K, W->u, K * sizeof(double));
    memcpy(c->d + 2 * K, p->P, (size_t)p->PS * sizeof(double));
    c->n[0] = p->nb; c->n[1] = p->PS;
    memcpy(c->n + 2, p->bstart, (K + 1) * sizeof(int)); memcpy(c->n + 2 + K + 1, p->bidx, K * sizeof(int));
    memcpy(c->n + 2 + 2 * K + 1, p->poff, (K + 1) * sizeof(int)); memcpy(c->n + 2 + 3 * K + 2, p->mblk, K * sizeof(int));
    memcpy(c->n + 2 + 4 * K + 2, p->mpos, K * sizeof(int));
    memcpy(c->on, W->on, K);
    return 0;
}

static int ck_load(WS *W, int K, const Ck *c) {
    Part *p = &W->cur;
    if (part_reserve(p, c->n[1] > 0 ? c->n[1] : 1)) return 1;
    memcpy(W->x, c->d, K * sizeof(double)); memcpy(W->u, c->d + K, K * sizeof(double));
    p->nb = c->n[0]; p->PS = c->n[1];
    memcpy(p->P, c->d + 2 * K, (size_t)p->PS * sizeof(double));
    memcpy(p->bstart, c->n + 2, (K + 1) * sizeof(int)); memcpy(p->bidx, c->n + 2 + K + 1, K * sizeof(int));
    memcpy(p->poff, c->n + 2 + 2 * K + 1, (K + 1) * sizeof(int)); memcpy(p->mblk, c->n + 2 + 3 * K + 2, K * sizeof(int));
    memcpy(p->mpos, c->n + 2 + 4 * K + 2, K * sizeof(int));
    memcpy(W->on, c->on, K);
    return 0;
}

/* The gradient of a loss L(e) in the state parameters, given de = dL/de [T]: g_om, g_al, g_dk [K] (added to).
   The design values (the covariance, so the gains) are held fixed. */
API int modal_grad(const MP *M, const double *y, const double *de, double *g_om, double *g_al, double *g_dk) {
    WS W;
    int T = M->T, K = M->K, NF = M->NF, frame = M->frame;
    int CK = frame * ((1024 + frame - 1) / frame), nseg = (T + CK - 1) / CK, seg, t, i, k, rc = 1;
    double *X = NULL, *U = NULL, *GX = NULL, *GU = NULL, *lx = NULL, *lu = NULL;
    Ck *ck = NULL;
    if (ws_init(M, &W)) { ws_free(&W); return 1; }
    ck = (Ck *)calloc(nseg, sizeof(Ck));
    X = (double *)malloc((size_t)(CK + 1) * K * sizeof(double)); U = (double *)malloc((size_t)(CK + 1) * K * sizeof(double));
    GX = (double *)malloc((size_t)CK * K * sizeof(double)); GU = (double *)malloc((size_t)CK * K * sizeof(double));
    lx = (double *)calloc(K, sizeof(double)); lu = (double *)calloc(K, sizeof(double));
    if (!ck || !X || !U || !GX || !GU || !lx || !lu) goto done;

    for (t = 0; t < T; t++) {
        if (t % frame == 0 && frame_update(M, &W, t)) goto done;
        if (t % CK == 0 && ck_save(&W, K, &ck[t / CK])) goto done;
        step(M, &W, y[t], 0, NULL);
    }
    for (seg = nseg - 1; seg >= 0; seg--) {
        int t0 = seg * CK, t1 = t0 + CK < T ? t0 + CK : T, L = t1 - t0;
        if (ck_load(&W, K, &ck[seg])) goto done;
        for (k = 0; k < K; k++) { W.gx[k] = 0.0; W.gu[k] = 0.0; }
        for (i = 0; i < L; i++) {
            t = t0 + i;
            if (t % frame == 0) {
                if (i == 0) set_coef(M, &W, t / frame);        /* the checkpoint holds this frame's partition */
                else if (frame_update(M, &W, t)) goto done;
            }
            memcpy(X + (size_t)i * K, W.x, K * sizeof(double)); memcpy(U + (size_t)i * K, W.u, K * sizeof(double));
            step(M, &W, y[t], 0, NULL);
            memcpy(GX + (size_t)i * K, W.gx, K * sizeof(double)); memcpy(GU + (size_t)i * K, W.gu, K * sizeof(double));
        }
        memcpy(X + (size_t)L * K, W.x, K * sizeof(double)); memcpy(U + (size_t)L * K, W.u, K * sizeof(double));
        for (i = L - 1; i >= 0; i--) {
            int f, fn;
            double ebar = 0.0;
            const double *xn = X + (size_t)(i + 1) * K, *un = U + (size_t)(i + 1) * K;
            const double *gx = GX + (size_t)i * K, *gu = GU + (size_t)i * K;
            t = t0 + i;
            f = t / frame; if (f >= NF) f = NF - 1;
            if (i == L - 1 || (t + 1) % frame == 0) set_coef(M, &W, f);
            if (M->act && (t + 1) % frame == 0 && t + 1 < T) {      /* a mode switched at t + 1 started from zero */
                fn = (t + 1) / frame; if (fn >= NF) fn = NF - 1;
                for (k = 0; k < K; k++) {
                    int g = M->grp[k];
                    if ((M->act[g * NF + fn] != 0) != (M->act[g * NF + f] != 0)) { lx[k] = 0.0; lu[k] = 0.0; }
                }
            }
            for (k = 0; k < K; k++) {
                double c = W.c[k], s = W.s[k], ga, dxp, dup;
                g_om[k] += -lx[k] * un[k] + lu[k] * xn[k];
                ga = -(lx[k] * xn[k] + lu[k] * un[k]);
                g_al[k] += ga;
                if (M->dmp && g_dk) g_dk[k] += ga * M->dmp[M->grp[k] * NF + f];
                dxp = c * lx[k] + s * lu[k]; dup = -s * lx[k] + c * lu[k];
                ebar += gx[k] * dxp + gu[k] * dup;
                lx[k] = dxp; lu[k] = dup;
            }
            ebar += de[t];
            for (k = 0; k < K; k++) lx[k] -= ebar;
        }
    }
    rc = 0;
done:
    if (ck) { for (seg = 0; seg < nseg; seg++) { free(ck[seg].d); free(ck[seg].n); free(ck[seg].on); } free(ck); }
    free(X); free(U); free(GX); free(GU); free(lx); free(lu);
    ws_free(&W);
    return rc;
}
