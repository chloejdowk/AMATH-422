/* Derived from sim.jl of litwin-kumar_doiron_formation_2014, Copyright (C) 2014 Ashok Litwin-Kumar.
 * Ported to C/MATLAB and modified. Distributed under the GNU GPL v3 or later; see LICENSE. */
/*
 * lkd_core.c : MEX core for the Litwin-Kumar & Doiron (2014) spiking network.
 *
 * Port of sim.jl (Litwin-Kumar, GPL v3) with sparse weight storage and multithreading.
 * Everything sim.jl does, including its quirks, is kept unless a P flag says otherwise
 * (P.quirk_julia).
 *
 * ---- How sim.jl's sequential cell loop is parallelised without changing its result ----
 * In sim.jl, for each time step the loop `for cc = 1:Ncells` does, per cell: (a) update that
 * cell's own state and detect its spike, then (b) spike-triggered plasticity / forwarding and
 * LTP, which read OTHER cells' variables (u, x, trace) and read/write weights.  Cell-to-cell
 * coupling within a step happens only through (b).  Hence:
 *   phase A (parallel): own-state update for all cells (writes new u, x, trace into separate
 *                       "new" buffers, keeping the "old" ones)
 *   phase B (serial)  : cells that spiked or satisfy the LTP condition are replayed in ascending
 *                       cell order; a read of another cell's u/x/trace at index dd uses the NEW
 *                       value if dd < c (already updated in sim.jl's loop) and the OLD value if
 *                       dd > c (not yet updated).  The LKD_STRICT build reproduces sim.jl's ordering
 *                       exactly.  The default (production) build differs in one respect: LTP for cells
 *                       meeting the LTP condition is applied in parallel after the step's serial
 *                       updates, not interleaved in cell order (matters only at weight bounds and for a
 *                       forwarded input reading a weight LTP changes in the same 0.1 ms step), and it
 *                       uses precomputed reciprocals (rounding-level differences).
 * Each cell has its own RNG stream (deterministic regardless of thread scheduling).
 *
 * Conventions: neurons 0-based.  Julia "cc < Ne" <=> c < eLim (Ne-1 if quirk_julia else Ne);
 *   Julia "cc <= Ne" <=> c < Ne.  W is sparse N x N, W(pre,post) (MATLAB CSC, i.e. by post).
 *
 * Call:  [S, R] = lkd_core(S, P, EV, PAT, REC)
 */
#include "mex.h"
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>
static inline double now_s(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec; }


/* ---------------- tiny spinning thread pool ----------------------------------------------------------
 * (dispatch_apply costs ~50us per call in kernel wakeups, too slow for 10^4 calls per simulated second.)
 * A batch is published by ONE atomic word  next = [epoch:24 | n:16 | idx:24].  A claim is fetch_add(1) on
 * that word, so epoch, item count and index are always read together: a late worker can never act on a
 * stale index or on the next batch's setup.  Function/context live in slot[epoch & 1]; a slot is only read
 * for a VALID claim (idx < n), and a batch cannot complete (so its slot cannot be reused) while a valid claim
 * is outstanding.
 */
#define MAXTHR 16
#define IDX_MASK 0xFFFFFFull
typedef struct { void (*fn)(void *, size_t); void *ctx; } Slot;
typedef struct {
    int nworkers; pthread_t th[MAXTHR];
    atomic_int stop;
    Slot slot[2];
    atomic_ullong next;      /* packed claim word */
    atomic_ullong done;
    unsigned long long epoch;  /* main thread only */
} Pool;
static Pool G;
static inline void claim_loop(void){
    for (;;){
        unsigned long long v = atomic_fetch_add(&G.next, 1ull);
        size_t idx = (size_t)(v & IDX_MASK), n = (size_t)((v >> 24) & 0xFFFFull);
        if (idx >= n) return;
        Slot sl = G.slot[(v >> 40) & 1];
        sl.fn(sl.ctx, idx);
        atomic_fetch_add(&G.done, 1ull);
    }
}
static void *worker_main(void *arg){
    (void)arg; long spins = 0;
    for (;;){
        unsigned long long w = atomic_load(&G.next);
        if ((size_t)(w & IDX_MASK) < (size_t)((w >> 24) & 0xFFFFull)){ claim_loop(); spins = 0; continue; }
        if (atomic_load(&G.stop)) return NULL;
        if (++spins > 4000) sched_yield();
    }
}
static void pool_start(int nthreads){
    atomic_store(&G.stop, 0); atomic_store(&G.next, 0ull); atomic_store(&G.done, 0ull); G.epoch = 0;
    G.nworkers = nthreads > 1 ? nthreads - 1 : 0; if (G.nworkers > MAXTHR) G.nworkers = MAXTHR;
    for (int i = 0; i < G.nworkers; i++) pthread_create(&G.th[i], NULL, worker_main, NULL);
}
static void pool_stop(void){
    atomic_store(&G.stop, 1);
    for (int i = 0; i < G.nworkers; i++) pthread_join(G.th[i], NULL);
    G.nworkers = 0;
}
static void pool_run(void (*fn)(void *, size_t), void *ctx, size_t n){
    if (n == 0) return;
    if (n > 0xFFFF) mexErrMsgIdAndTxt("lkd:pool", "too many items");
    G.epoch++;
    G.slot[G.epoch & 1].fn = fn; G.slot[G.epoch & 1].ctx = ctx;
    atomic_store(&G.done, 0ull);
    atomic_store(&G.next, (G.epoch << 40) | ((unsigned long long)n << 24));
    claim_loop();
    while (atomic_load(&G.done) < (unsigned long long)n) { }
}

/* ---------------- RNG: xoshiro256++, one stream per cell ----------------- */
static inline uint64_t rotl(uint64_t x, int k){ return (x << k) | (x >> (64 - k)); }
static inline uint64_t nextu64(uint64_t *s){
    uint64_t r = rotl(s[0] + s[3], 23) + s[0];
    uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t; s[3] = rotl(s[3], 45);
    return r;
}
static uint64_t splitmix64(uint64_t *x){
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* ---------------- parameters --------------------------------------------- */
typedef struct {
    int Ne, Ni, N, eLim;
    double taue, taui, vleake, vleaki, deltathe, C, erev, irev, vth0, ath, tauth, vre, taurefrac;
    double aw_adapt, bw_adapt, tauw_adapt;
    double taue_r, taue_d, taui_r, taui_d, jex, jix;
    double jeemin, jeemax, jeimin, jeimax;
    double altd, altp, thetaltd, thetaltp, tauu, tauv, taux;
    double tauy, eta;
    double dt, vpeak;
    long long inormalize;
    double t_estdp_on, t_istdp_on;
    int norm_on, estdp_on, istdp_on, recurE;
    /* precomputed constants for the fast (non-STRICT) arithmetic */
    double k_y, k_er, k_ed, k_ir, k_id, k_th, k_w, k_u, k_v, k_x, inv_taue, inv_taui, invC, inv_dge, inv_dgi, inv_dthe;
} Par;

/* ---------------- shared context for the worker -------------------------- */
#define NCHUNK 64
typedef struct {
    Par p;
    int N, Ne, eLim;
    double *v, *vth, *wadapt, *lastSpike, *vb, *xer, *xed, *xir, *xid, *fEp, *fIp, *nextx, *rx, *ns;
    double *tro, *trn, *uo, *un, *xo, *xn;       /* old/new buffers (trace, u, x) */
    uint64_t *rng;                               /* 4*N */
    const double *expstream; mwSize expL;        /* test hook: expL x N matrix of Exp(1) draws */
    double *expi;                                /* per-cell index into expstream */
    double t;
    int estdp_active;
    int lo[NCHUNK], hi[NCHUNK];
    int *clist[NCHUNK]; int ccount[NCHUNK];      /* cells needing phase B, per chunk */
    unsigned char *flag;                         /* bit0 spiked, bit1 LTP condition */
    volatile int err;
} Ctx;

static inline double rexp_c(Ctx *C, int c){
    if (C->expstream){
        mwSize i = (mwSize)C->expi[c];
        if (i >= C->expL){ C->err = 1; return 1.0; }
        C->expi[c] = (double)(i + 1);
        return C->expstream[i + C->expL * (mwSize)c];
    }
    uint64_t *s = C->rng + 4 * (size_t)c;
    double u = (double)((nextu64(s) >> 11) + 1) * (1.0 / 9007199254740992.0);   /* (0,1] */
    return -log(u);
}

#ifdef LKD_STRICT
/* phase A: own-state update of all cells in one chunk (everything in sim.jl's per-cell loop that precedes
 * the plasticity blocks).  Pointers/parameters are hoisted into locals so the compiler can keep them in registers. */
static void chunk_worker(void *vp, size_t k){
    Ctx *C = (Ctx *)vp; int n = 0;
    const Par p = C->p; const double dt = p.dt, t = C->t; const int eLim = C->eLim; const int estdp_active = C->estdp_active;
    double *restrict V = C->v, *restrict VTH = C->vth, *restrict WAD = C->wadapt, *restrict LS = C->lastSpike, *restrict VB = C->vb;
    double *restrict XER = C->xer, *restrict XED = C->xed, *restrict XIR = C->xir, *restrict XID = C->xid;
    double *restrict FEP = C->fEp, *restrict FIP = C->fIp, *restrict NX = C->nextx, *restrict RXV = C->rx, *restrict NSP = C->ns;
    const double *restrict TRO = C->tro, *restrict UO = C->uo, *restrict XO = C->xo;
    double *restrict TRN = C->trn, *restrict UN = C->un, *restrict XN = C->xn;
    unsigned char *restrict FLG = C->flag; int *restrict CL = C->clist[k];
    for (int c = C->lo[k]; c < C->hi[k]; c++){
        unsigned char fl = 0;

    
    
    double tr = TRO[c];
    tr -= dt * tr / p.tauy;
    while (t > NX[c]){
        NX[c] += rexp_c(C, c) / RXV[c];
        FEP[c] += (c < eLim) ? p.jex : p.jix;
    }
    XER[c] += -dt * XER[c] / p.taue_r + FEP[c];
    XED[c] += -dt * XED[c] / p.taue_d + FEP[c];
    XIR[c] += -dt * XIR[c] / p.taui_r + FIP[c];
    XID[c] += -dt * XID[c] / p.taui_d + FIP[c];
    double un = UO[c], xn = XO[c];
    if (c < eLim){
        VTH[c] += dt * (p.vth0 - VTH[c]) / p.tauth;
        WAD[c] += dt * (p.aw_adapt * (V[c] - p.vleake) - WAD[c]) / p.tauw_adapt;
        un += dt * (V[c] - un) / p.tauu;
        VB[c] += dt * (V[c] - VB[c]) / p.tauv;
        xn -= dt * xn / p.taux;
    }

    if (t > (LS[c] + p.taurefrac)){
        int sp = 0;
        double v = V[c];
        double ge = (XED[c] - XER[c]) / (p.taue_d - p.taue_r);
        double gi = (XID[c] - XIR[c]) / (p.taui_d - p.taui_r);
        if (c < eLim){
            double dv = (p.vleake - v + p.deltathe * exp((v - VTH[c]) / p.deltathe)) / p.taue
                      + ge * (p.erev - v) / p.C + gi * (p.irev - v) / p.C - WAD[c] / p.C;
            v += dt * dv;
            if (v > p.vpeak){ sp = 1; WAD[c] += p.bw_adapt; }
        } else {
            double dv = (p.vleaki - v) / p.taui + ge * (p.erev - v) / p.C + gi * (p.irev - v) / p.C;
            v += dt * dv;
            if (v > p.vth0) sp = 1;
        }
        if (sp){
            v = p.vre; LS[c] = t; NSP[c] += 1.0;
            tr += 1.0;
            if (c < eLim){ xn += 1.0 / p.taux; VTH[c] = p.vth0 + p.ath; }
            fl |= 1;
        }
        V[c] = v;
    }
    TRN[c] = tr; UN[c] = un; XN[c] = xn;
    if (estdp_active && c < eLim && V[c] > p.thetaltp && VB[c] > p.thetaltd) fl |= 2;
    FLG[c] = fl;
        if (FLG[c]) CL[n++] = c;
    }
    C->ccount[k] = n;
}
#else
/* Fast version of phase A. Cells are independent in this phase (each reads and writes only its own state), so the
 * per-cell loop of sim.jl is split into passes over a chunk: the same operations in the same order for every cell,
 * but the linear filter updates vectorize and the external-input loop has no unpredictable branch.  Results are
 * bit-identical to the single-loop form with the same compiler flags. */
#define MAXCHUNKLEN 512
static void chunk_range(Ctx *C, size_t k, int lo, int hi){
    int n = 0;
    const Par p = C->p; const double dt = p.dt, t = C->t; const int estdp_active = C->estdp_active;
    double *restrict V = C->v, *restrict VTH = C->vth, *restrict WAD = C->wadapt, *restrict LS = C->lastSpike, *restrict VB = C->vb;
    double *restrict XER = C->xer, *restrict XED = C->xed, *restrict XIR = C->xir, *restrict XID = C->xid;
    double *restrict FEP = C->fEp, *restrict FIP = C->fIp, *restrict NX = C->nextx, *restrict RXV = C->rx, *restrict NSP = C->ns;
    const double *restrict TRO = C->tro, *restrict UO = C->uo, *restrict XO = C->xo;
    double *restrict TRN = C->trn, *restrict UN = C->un, *restrict XN = C->xn;
    unsigned char *restrict FLG = C->flag; int *restrict CL = C->clist[k] + C->ccount[k];
    const int mid = C->eLim < lo ? lo : (C->eLim > hi ? hi : C->eLim);   /* [lo,mid) excitatory type, [mid,hi) inhibitory type */

    /* external Poisson input: list the cells that receive an event, then draw only for those */
    int due[MAXCHUNKLEN]; int nd = 0;
    for (int c = lo; c < hi; c++){ due[nd] = c; nd += (t > NX[c]); }
    for (int m = 0; m < nd; m++){
        const int c = due[m];
        do {
            NX[c] += rexp_c(C, c) / RXV[c];
            FEP[c] += (c < C->eLim) ? p.jex : p.jix;
        } while (t > NX[c]);
    }
    /* linear filters */
    for (int c = lo; c < hi; c++){
        TRN[c] = TRO[c] - p.k_y * TRO[c];
        XER[c] += -p.k_er * XER[c] + FEP[c];
        XED[c] += -p.k_ed * XED[c] + FEP[c];
        XIR[c] += -p.k_ir * XIR[c] + FIP[c];
        XID[c] += -p.k_id * XID[c] + FIP[c];
    }
    for (int c = lo; c < mid; c++){
        const double vc = V[c];
        VTH[c] += p.k_th * (p.vth0 - VTH[c]);
        WAD[c] += p.k_w * (p.aw_adapt * (vc - p.vleake) - WAD[c]);
        UN[c] = UO[c] + p.k_u * (vc - UO[c]);
        VB[c] += p.k_v * (vc - VB[c]);
        XN[c] = XO[c] - p.k_x * XO[c];
    }
    for (int c = mid; c < hi; c++){ UN[c] = UO[c]; XN[c] = XO[c]; }
    /* membrane potential and spikes */
    for (int c = lo; c < mid; c++){
        unsigned char fl = 0;
        if (t > (LS[c] + p.taurefrac)){
            double v = V[c];
            const double ge = (XED[c] - XER[c]) * p.inv_dge;
            const double gi = (XID[c] - XIR[c]) * p.inv_dgi;
            const double dv = (p.vleake - v + p.deltathe * exp((v - VTH[c]) * p.inv_dthe)) * p.inv_taue
                            + p.invC * (ge * (p.erev - v) + gi * (p.irev - v) - WAD[c]);
            v += dt * dv;
            if (v > p.vpeak){
                WAD[c] += p.bw_adapt; v = p.vre; LS[c] = t; NSP[c] += 1.0;
                TRN[c] += 1.0; XN[c] += 1.0 / p.taux; VTH[c] = p.vth0 + p.ath; fl = 1;
            }
            V[c] = v;
        }
        if (estdp_active && V[c] > p.thetaltp && VB[c] > p.thetaltd) fl |= 2;
        FLG[c] = fl;
        if (fl) CL[n++] = c;
    }
    for (int c = mid; c < hi; c++){
        unsigned char fl = 0;
        if (t > (LS[c] + p.taurefrac)){
            double v = V[c];
            const double ge = (XED[c] - XER[c]) * p.inv_dge;
            const double gi = (XID[c] - XIR[c]) * p.inv_dgi;
            const double dv = (p.vleaki - v) * p.inv_taui + p.invC * (ge * (p.erev - v) + gi * (p.irev - v));
            v += dt * dv;
            if (v > p.vth0){ v = p.vre; LS[c] = t; NSP[c] += 1.0; TRN[c] += 1.0; fl = 1; }
            V[c] = v;
        }
        FLG[c] = fl;
        if (fl) CL[n++] = c;
    }
    C->ccount[k] += n;
}
static void chunk_worker(void *vp, size_t k){
    Ctx *C = (Ctx *)vp;
    C->ccount[k] = 0;
    for (int lo = C->lo[k]; lo < C->hi[k]; lo += MAXCHUNKLEN)
        chunk_range(C, k, lo, lo + MAXCHUNKLEN < C->hi[k] ? lo + MAXCHUNKLEN : C->hi[k]);
}
#endif

/* ---------------- LTP: per-cell, writes only that cell's incoming E weights ---------------- */
typedef struct {
    const mwIndex *jc; const mwIndex *ir; double *w; const int *nEin;
    const double *xo, *xn, *v, *vb; const int *list;
    double dt, altp, thetaltp, thetaltd, jeemax;
} LtpCtx;
static void ltp_cell(const LtpCtx *L, int c){
    const double vc = L->v[c], vbc = L->vb[c];
    const mwIndex e0 = L->jc[c], e1 = e0 + L->nEin[c];
    double *restrict w = L->w;
#ifdef LKD_STRICT
    for (mwIndex e = e0; e < e1; e++){
        if (w[e] == 0.0) continue;
        int dd = (int)L->ir[e];
        double xd = (dd < c) ? L->xn[dd] : L->xo[dd];
        double nw = w[e] + L->dt * L->altp * xd * (vc - L->thetaltp) * (vbc - L->thetaltd);
        if (nw > L->jeemax) nw = L->jeemax;
        w[e] = nw;
    }
#else
    const double coef = L->dt * L->altp * (vc - L->thetaltp) * (vbc - L->thetaltd);
    const double *restrict xn = L->xn, *restrict xo = L->xo; const mwIndex *restrict ir = L->ir; const double top = L->jeemax;
    /* presynaptic indices are sorted: those below c read the new x, the rest the old x (no per-synapse branch) */
    mwIndex a = e0, b = e1;
    while (a < b){ const mwIndex m = a + (b - a) / 2; if (ir[m] < (mwIndex)c) a = m + 1; else b = m; }
    for (mwIndex e = e0; e < a; e++){
        const double old = w[e], nw = old + coef * xn[ir[e]];
        w[e] = old == 0.0 ? old : (nw > top ? top : nw);
    }
    for (mwIndex e = a; e < e1; e++){
        const double old = w[e], nw = old + coef * xo[ir[e]];
        w[e] = old == 0.0 ? old : (nw > top ? top : nw);
    }
#endif
}
__attribute__((unused)) static void ltp_worker(void *vp, size_t i){ const LtpCtx *L = (const LtpCtx *)vp; ltp_cell(L, L->list[i]); }

/* ---------------- normalization worker ----------------------------------- */
typedef struct {
    const mwIndex *jc; const mwIndex *ir; double *w;
    const int *nEin; const double *sumwee0; const double *Nee;
    double jeemin, jeemax; size_t Ne;
} NormCtx;

#define NORM_BLOCK 64
static void norm_post(NormCtx *c, size_t cc){
    mwIndex k0 = c->jc[cc], k1 = k0 + c->nEin[cc];   /* E pre entries are first (CSC sorted by pre) */
    double sumwee = 0.0;
    for (mwIndex k = k0; k < k1; k++) sumwee += c->w[k];
    double sh = (sumwee - c->sumwee0[cc]) / c->Nee[cc];
    for (mwIndex k = k0; k < k1; k++){
        if (c->w[k] > 0.0){
            double x = c->w[k] - sh;
            if (x < c->jeemin) x = c->jeemin; else if (x > c->jeemax) x = c->jeemax;
            c->w[k] = x;
        }
    }
}
static void norm_worker(void *ctxp, size_t blk){
    NormCtx *c = (NormCtx *)ctxp;
    size_t lo = blk * NORM_BLOCK, hi = lo + NORM_BLOCK; if (hi > c->Ne) hi = c->Ne;
    for (size_t cc = lo; cc < hi; cc++) norm_post(c, cc);
}

/* ---------------- helpers to read MATLAB structs ------------------------- */
static mxArray *fld(const mxArray *s, const char *name){
    mxArray *f = mxGetField(s, 0, name);
    if (!f) mexErrMsgIdAndTxt("lkd:field", "missing field '%s'", name);
    return f;
}
static double getd(const mxArray *s, const char *name){ return mxGetScalar(fld(s, name)); }
static double *getv(const mxArray *s, const char *name, mwSize n){
    mxArray *f = fld(s, name);
    if (!mxIsDouble(f) || mxIsComplex(f) || mxIsSparse(f)) mexErrMsgIdAndTxt("lkd:type", "field '%s' must be real double", name);
    if (n && mxGetNumberOfElements(f) != n) mexErrMsgIdAndTxt("lkd:size", "field '%s' has wrong length (%d vs %d)", name, (int)mxGetNumberOfElements(f), (int)n);
    return mxGetPr(f);
}

typedef struct { double *d; size_t n, cap; } Buf;
static void buf_push(Buf *b, double a, double t){
    if (b->n + 2 > b->cap){ b->cap = b->cap ? b->cap * 2 : (1u << 20); b->d = (double *)mxRealloc(b->d, b->cap * sizeof(double)); }
    b->d[b->n++] = a; b->d[b->n++] = t;
}

/* ---------------- main ---------------------------------------------------- */
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]){
    if (nrhs != 5) mexErrMsgIdAndTxt("lkd:args", "usage: [S,R] = lkd_core(S,P,EV,PAT,REC)");
    plhs[0] = mxDuplicateArray(prhs[0]);
    mxArray *S = plhs[0];
    const mxArray *P = prhs[1];
    const mxArray *EVm = prhs[2], *PATm = prhs[3], *REC = prhs[4];

    Ctx *C = (Ctx *)mxCalloc(1, sizeof(Ctx));
    Par *pp = &C->p;
    pp->Ne = (int)getd(P, "Ne"); pp->Ni = (int)getd(P, "Ni"); pp->N = pp->Ne + pp->Ni;
    pp->eLim = (getd(P, "quirk_julia") != 0) ? pp->Ne - 1 : pp->Ne;
    pp->taue = getd(P, "taue"); pp->taui = getd(P, "taui"); pp->vleake = getd(P, "vleake"); pp->vleaki = getd(P, "vleaki");
    pp->deltathe = getd(P, "deltathe"); pp->C = getd(P, "C"); pp->erev = getd(P, "erev"); pp->irev = getd(P, "irev");
    pp->vth0 = getd(P, "vth0"); pp->ath = getd(P, "ath"); pp->tauth = getd(P, "tauth"); pp->vre = getd(P, "vre");
    pp->taurefrac = getd(P, "taurefrac"); pp->aw_adapt = getd(P, "aw_adapt"); pp->bw_adapt = getd(P, "bw_adapt");
    pp->tauw_adapt = getd(P, "tauw_adapt");
    pp->taue_r = getd(P, "tauerise"); pp->taue_d = getd(P, "tauedecay"); pp->taui_r = getd(P, "tauirise"); pp->taui_d = getd(P, "tauidecay");
    pp->jex = getd(P, "jex"); pp->jix = getd(P, "jix");
    pp->jeemin = getd(P, "jeemin"); pp->jeemax = getd(P, "jeemax"); pp->jeimin = getd(P, "jeimin"); pp->jeimax = getd(P, "jeimax");
    pp->altd = getd(P, "altd"); pp->altp = getd(P, "altp"); pp->thetaltd = getd(P, "thetaltd"); pp->thetaltp = getd(P, "thetaltp");
    pp->tauu = getd(P, "tauu"); pp->tauv = getd(P, "tauv"); pp->taux = getd(P, "taux");
    pp->tauy = getd(P, "tauy"); pp->eta = getd(P, "eta");
    pp->dt = getd(P, "dt"); pp->vpeak = getd(P, "vpeak");
    pp->inormalize = (long long)llround(getd(P, "dtnormalize") / pp->dt);
    pp->t_estdp_on = getd(P, "t_estdp_on"); pp->t_istdp_on = getd(P, "t_istdp_on");
    pp->norm_on = getd(P, "norm_on") != 0; pp->estdp_on = getd(P, "estdp_on") != 0;
    pp->istdp_on = getd(P, "istdp_on") != 0; pp->recurE = getd(P, "recurE") != 0;
    pp->k_y = pp->dt / pp->tauy; pp->k_er = pp->dt / pp->taue_r; pp->k_ed = pp->dt / pp->taue_d;
    pp->k_ir = pp->dt / pp->taui_r; pp->k_id = pp->dt / pp->taui_d; pp->k_th = pp->dt / pp->tauth;
    pp->k_w = pp->dt / pp->tauw_adapt; pp->k_u = pp->dt / pp->tauu; pp->k_v = pp->dt / pp->tauv; pp->k_x = pp->dt / pp->taux;
    pp->inv_taue = 1.0 / pp->taue; pp->inv_taui = 1.0 / pp->taui; pp->invC = 1.0 / pp->C;
    pp->inv_dge = 1.0 / (pp->taue_d - pp->taue_r); pp->inv_dgi = 1.0 / (pp->taui_d - pp->taui_r); pp->inv_dthe = 1.0 / pp->deltathe;
    const Par p = *pp;
    double Tdur = getd(P, "T");
    long long nsteps = (long long)llround(Tdur / p.dt);
    const int N = p.N, Ne = p.Ne, eLim = p.eLim;
    const double dt = p.dt;
    C->N = N; C->Ne = Ne; C->eLim = eLim;

    /* ---- state ---- */
    C->v = getv(S, "v", N); C->vth = getv(S, "vth", N); C->wadapt = getv(S, "wadapt", N);
    C->lastSpike = getv(S, "lastSpike", N); C->vb = getv(S, "vb", N);
    C->xer = getv(S, "xer", N); C->xed = getv(S, "xed", N); C->xir = getv(S, "xir", N); C->xid = getv(S, "xid", N);
    double *fE_S = getv(S, "fE", N), *fI_S = getv(S, "fI", N);
    C->nextx = getv(S, "nextx", N); C->rx = getv(S, "rx", N); C->ns = getv(S, "ns", N);
    double *trace_S = getv(S, "trace", N), *u_S = getv(S, "u", N), *x_S = getv(S, "x", N);
    double *sumwee0 = getv(S, "sumwee0", Ne), *Nee = getv(S, "Nee", Ne);
    double *r0vec = getv(P, "r0vec", N);
    double *ttp = getv(S, "tt", 1);
    long long tt0 = (long long)llround(*ttp);

    /* double buffers */
    C->tro = trace_S; C->uo = u_S; C->xo = x_S;
    C->trn = (double *)mxMalloc(N * sizeof(double)); C->un = (double *)mxMalloc(N * sizeof(double)); C->xn = (double *)mxMalloc(N * sizeof(double));
    C->fEp = fE_S; C->fIp = fI_S;
    double *fE = (double *)mxCalloc(N, sizeof(double)), *fI = (double *)mxCalloc(N, sizeof(double));

    /* RNG: 4 x N uint64; zero state => seed from S.rng_seed */
    mxArray *rngm = fld(S, "rng");
    if (mxGetClassID(rngm) != mxUINT64_CLASS || mxGetNumberOfElements(rngm) != 4 * (mwSize)N) mexErrMsgIdAndTxt("lkd:rng", "S.rng must be 4 x N uint64");
    C->rng = (uint64_t *)mxGetData(rngm);
    {
        uint64_t seed = (uint64_t)llround(getd(S, "rng_seed"));
        for (int c = 0; c < N; c++){
            uint64_t *s = C->rng + 4 * (size_t)c;
            if (!(s[0] | s[1] | s[2] | s[3])){
                uint64_t sm = seed * 0x2545F4914F6CDD1DULL + (uint64_t)c * 0x9E3779B97F4A7C15ULL + 12345;
                for (int k = 0; k < 4; k++) s[k] = splitmix64(&sm);
            }
        }
    }
    C->expstream = NULL;
    {
        mxArray *es = mxGetField(S, 0, "expstream");
        if (es && !mxIsEmpty(es)){ C->expstream = mxGetPr(es); C->expL = mxGetM(es); C->expi = getv(S, "expstream_i", N); }
    }

    /* ---- weights (sparse CSC by post) ---- */
    mxArray *Wm = fld(S, "W");
    if (!mxIsSparse(Wm) || (int)mxGetM(Wm) != N || (int)mxGetN(Wm) != N) mexErrMsgIdAndTxt("lkd:W", "S.W must be sparse N x N");
    mwIndex *jc = mxGetJc(Wm), *ir = mxGetIr(Wm);
    double *w = mxGetPr(Wm);
    size_t nnz = jc[N];
    int *nEin = (int *)mxCalloc(N, sizeof(int));
    for (int j = 0; j < N; j++){
        mwIndex k = jc[j], k1 = jc[j + 1]; int cnt = 0;
        while (k < k1 && ir[k] < (mwIndex)Ne){ cnt++; k++; }
        nEin[j] = cnt;
    }
    mwIndex *rp = (mwIndex *)mxCalloc(N + 1, sizeof(mwIndex));
    for (size_t k = 0; k < nnz; k++) rp[ir[k] + 1]++;
    for (int i = 0; i < N; i++) rp[i + 1] += rp[i];
    int *rpost = (int *)mxMalloc(nnz * sizeof(int));
    size_t *reid = (size_t *)mxMalloc(nnz * sizeof(size_t));
    {
        mwIndex *fill = (mwIndex *)mxMalloc(N * sizeof(mwIndex)); memcpy(fill, rp, N * sizeof(mwIndex));
        for (int j = 0; j < N; j++) for (mwIndex k = jc[j]; k < jc[j + 1]; k++){ mwIndex i = ir[k]; rpost[fill[i]] = j; reid[fill[i]] = k; fill[i]++; }
        mxFree(fill);
    }

    /* ---- events and patterns ---- */
    size_t nev = mxGetM(EVm); const double *EV = mxGetPr(EVm);
    size_t npat = mxGetM(PATm), nmax = mxGetN(PATm); const double *PAT = mxGetPr(PATm);
    size_t ev = 0;
    for (size_t e = 0; e < nev; e++){      /* validate before any thread starts, so errors cannot strand workers */
        long long ip = (long long)llround(EV[e + nev]) - 1;
        if (ip < 0 || (size_t)ip >= npat) mexErrMsgIdAndTxt("lkd:pat", "event %d refers to pattern %d, but only %d patterns given", (int)e + 1, (int)ip + 1, (int)npat);
        for (size_t m = 0; m < nmax; m++){
            long long idx = (long long)llround(PAT[ip + npat * m]);
            if (idx == -1) break;
            if (idx < 1 || idx > N) mexErrMsgIdAndTxt("lkd:pat", "pattern %d contains neuron index %d outside 1..%d", (int)ip + 1, (int)idx, N);
        }
        if (e > 0 && EV[e] < EV[e - 1]) mexErrMsgIdAndTxt("lkd:pat", "events must be sorted by time");
    }

    /* ---- chunks ---- */
    C->flag = (unsigned char *)mxCalloc(N, 1);
    for (int k = 0; k < NCHUNK; k++){
        C->lo[k] = (int)((long long)N * k / NCHUNK); C->hi[k] = (int)((long long)N * (k + 1) / NCHUNK);
        C->clist[k] = (int *)mxMalloc((C->hi[k] - C->lo[k] + 1) * sizeof(int));
    }

    /* ---- recording ---- */
    double bin_ms = getd(REC, "bin_ms");
    long long nbins = (long long)ceil(Tdur / bin_ms) + 1;
    mxArray *Ecnt = mxCreateDoubleMatrix(nbins, 1, mxREAL), *Icnt = mxCreateDoubleMatrix(nbins, 1, mxREAL);
    double *ecnt = mxGetPr(Ecnt), *icnt = mxGetPr(Icnt);
    const double *maskA = getv(REC, "maskA", N), *maskB = getv(REC, "maskB", N);
    int npopA = (int)getd(REC, "npopA"), npopB = (int)getd(REC, "npopB");
    uint32_t *mA = (uint32_t *)mxMalloc(N * sizeof(uint32_t)), *mB = (uint32_t *)mxMalloc(N * sizeof(uint32_t));
    for (int i = 0; i < N; i++){ mA[i] = (uint32_t)maskA[i]; mB[i] = (uint32_t)maskB[i]; }
    mxArray *Acnt = mxCreateDoubleMatrix(nbins, npopA > 0 ? npopA : 1, mxREAL);
    double *acnt = mxGetPr(Acnt);
    double wrec_ms = getd(REC, "wrec_ms");
    long long wrecSteps = wrec_ms > 0 ? (long long)llround(wrec_ms / dt) : 0;
    long long nrec = wrecSteps > 0 ? nsteps / wrecSteps + 1 : 0;
    int npopW[2] = { npopA, npopB };
    mwSize wdims[4] = { (mwSize)nrec, 32, 2, 2 };
    mxArray *Wrec = mxCreateNumericArray(4, wdims, mxDOUBLE_CLASS, mxREAL);
    double *wrecp = mxGetPr(Wrec);
    const double *rwin = mxGetPr(fld(REC, "windows")); size_t nwin = mxGetM(fld(REC, "windows"));
    Buf raster = { NULL, 0, 0 };

    NormCtx nc = { jc, ir, w, nEin, sumwee0, Nee, p.jeemin, p.jeemax, (size_t)Ne };
    const double tstart = dt * (double)tt0;

    #define DO_WREC(ridx) do { \
        for (int set = 0; set < 2; set++){ \
            int npp = npopW[set]; if (npp <= 0) continue; \
            const uint32_t *mk = set == 0 ? mA : mB; \
            double sin_[32] = {0}, nin_[32] = {0}, sout_[32] = {0}, nout_[32] = {0}; \
            for (int j = 0; j < Ne; j++){ \
                uint32_t mj = mk[j]; \
                for (mwIndex k = jc[j]; k < jc[j] + nEin[j]; k++){ \
                    uint32_t mi = mk[ir[k]]; double wk = w[k]; \
                    uint32_t both = mi & mj; \
                    while (both){ int b = __builtin_ctz(both); both &= both - 1; sin_[b] += wk; nin_[b] += 1; } \
                    uint32_t outm = mi & ~mj; \
                    while (outm){ int b = __builtin_ctz(outm); outm &= outm - 1; sout_[b] += wk; nout_[b] += 1; } \
                } \
            } \
            for (int b = 0; b < npp && b < 32; b++){ \
                wrecp[(ridx) + nrec * (b + 32 * (0 + 2 * set))] = nin_[b] > 0 ? sin_[b] / nin_[b] : NAN; \
                wrecp[(ridx) + nrec * (b + 32 * (1 + 2 * set))] = nout_[b] > 0 ? sout_[b] / nout_[b] : NAN; \
            } \
        } } while (0)

    double t_norm = 0, t_A = 0, t_B = 0, t_wrec = 0, t0_; int verbose = mxGetField(P, 0, "verbose") ? (int)getd(P, "verbose") : 0;
    if (wrecSteps > 0) DO_WREC(0);

    int nthr = 8;
    { long ncpu = sysconf(_SC_NPROCESSORS_ONLN); if (ncpu > 0) nthr = (int)ncpu; }
    if (nthr > MAXTHR) nthr = MAXTHR;
    { mxArray *nt = mxGetField(P, 0, "nthreads"); if (nt && mxGetScalar(nt) >= 1) nthr = (int)mxGetScalar(nt); }
    pool_start(nthr);
    int loop_err = 0; double n_Esp = 0, n_Isp = 0, n_ltp = 0;
    int *ltp_list = (int *)mxMalloc((N + 1) * sizeof(int)); int nltp = 0;
    LtpCtx LC = { jc, ir, w, nEin, NULL, NULL, C->v, C->vb, ltp_list, dt, p.altp, p.thetaltp, p.thetaltd, p.jeemax };

    for (long long step = tt0 + 1; step <= tt0 + nsteps; step++){
        const double t = dt * (double)step, tprev = dt * (double)(step - 1);
        memset(fE, 0, N * sizeof(double)); memset(fI, 0, N * sizeof(double));
        const long long srel = step - tt0;
        long long bin = (long long)((t - tstart) / bin_ms); if (bin >= nbins) bin = nbins - 1;

        /* stimulation events (Julia: tprev < T && t >= T) */
        while (ev < nev && EV[ev] <= t){
            double T = EV[ev];
            if (T > tprev){
                long long ip = (long long)llround(EV[ev + nev]) - 1; double dr = EV[ev + 2 * nev];
                for (size_t m = 0; m < nmax; m++){
                    long long idx = (long long)llround(PAT[ip + npat * m]);
                    if (idx == -1) break;
                    C->rx[idx - 1] += dr;
                }
            }
            ev++;
        }

        t0_ = now_s();
        if (p.norm_on && (step % p.inormalize == 0)) pool_run(norm_worker, &nc, ((size_t)Ne + NORM_BLOCK - 1) / NORM_BLOCK);
        t_norm += now_s() - t0_;

        int inwin = 0;
        for (size_t wi = 0; wi < nwin; wi++) if (t > rwin[wi] && t <= rwin[wi + nwin]) { inwin = 1; break; }
        const int estdp_active = p.estdp_on && (t > p.t_estdp_on);
        const int istdp_active = p.istdp_on && (t > p.t_istdp_on);
        C->t = t; C->estdp_active = estdp_active;

        /* ---- phase A (parallel) ---- */
        t0_ = now_s();
        pool_run(chunk_worker, C, NCHUNK);
        t_A += now_s() - t0_; t0_ = now_s();
        if (C->err){ loop_err = 1; break; }

        /* ---- phase B (serial, ascending cell order) ---- */
        const double *tro = C->tro, *trn = C->trn, *uo = C->uo, *un = C->un, *xo = C->xo, *xn = C->xn;
        LC.xo = xo; LC.xn = xn; nltp = 0;
        for (int k = 0; k < NCHUNK; k++){
            for (int m = 0; m < C->ccount[k]; m++){
                const int c = C->clist[k][m]; const unsigned char fl = C->flag[c];
                if (fl & 2) n_ltp += 1;
                if (fl & 1){
                    if (c < Ne) n_Esp += 1; else n_Isp += 1;
                    if (inwin) buf_push(&raster, (double)(c + 1), t);
                    if (c < Ne){
                        ecnt[bin] += 1.0;
                        if (npopA > 0){ uint32_t mm = mA[c]; while (mm){ int b = __builtin_ctz(mm); mm &= mm - 1; acnt[bin + nbins * b] += 1.0; } }
                    } else icnt[bin] += 1.0;

                    if (c < Ne){
                        if (p.recurE) for (mwIndex e = rp[c]; e < rp[c + 1]; e++) fE[rpost[e]] += w[reid[e]];
                    } else {
                        for (mwIndex e = rp[c]; e < rp[c + 1]; e++) fI[rpost[e]] += w[reid[e]];
                    }

                    /* inhibitory STDP */
                    if (istdp_active){
                        if (c < eLim){
                            for (mwIndex e = jc[c] + nEin[c]; e < jc[c + 1]; e++){
                                if (w[e] == 0.0) continue;
                                int i = (int)ir[e];
                                double tri = (i < c) ? trn[i] : tro[i];
                                double nw = w[e] + p.eta * tri;
                                if (nw > p.jeimax) nw = p.jeimax;
                                w[e] = nw;
                            }
                        } else {
                            for (mwIndex e = rp[c]; e < rp[c + 1]; e++){
                                int dd = rpost[e]; if (dd >= Ne) break;
                                size_t id = reid[e];
                                if (w[id] == 0.0) continue;
                                double trd = (dd < c) ? trn[dd] : tro[dd];
                                double nw = w[id] + p.eta * (trd - 2.0 * r0vec[dd] * p.tauy);
                                if (nw > p.jeimax) nw = p.jeimax; else if (nw < p.jeimin) nw = p.jeimin;
                                w[id] = nw;
                            }
                        }
                    }
                    /* voltage-based STDP, LTD component */
                    if (estdp_active && c < eLim){
                        for (mwIndex e = rp[c]; e < rp[c + 1]; e++){
                            int dd = rpost[e]; if (dd >= Ne) break;
                            size_t id = reid[e];
                            if (w[id] == 0.0) continue;
                            double ud = (dd < c) ? un[dd] : uo[dd];
                            if (ud > p.thetaltd){
                                double nw = w[id] - p.altd * (ud - p.thetaltd);
                                if (nw < p.jeemin) nw = p.jeemin;
                                w[id] = nw;
                            }
                        }
                    }
                }
                /* voltage-based STDP, LTP component */
                if (fl & 2){
#ifdef LKD_STRICT
                    ltp_cell(&LC, c);                  /* exact sim.jl order: interleaved with other cells' updates */
#else
                    ltp_list[nltp++] = c;              /* production: deferred, run in parallel after the serial updates */
#endif
                }
            }
        }

#ifndef LKD_STRICT
        if (nltp > 0){
            if (nltp < 4) { for (int m = 0; m < nltp; m++) ltp_cell(&LC, ltp_list[m]); }
            else pool_run(ltp_worker, &LC, (size_t)nltp);
        }
#endif
        t_B += now_s() - t0_;
        /* end of step: roll buffers */
        { double *tmp;
          tmp = C->tro; C->tro = C->trn; C->trn = tmp;
          tmp = C->uo;  C->uo = C->un;   C->un = tmp;
          tmp = C->xo;  C->xo = C->xn;   C->xn = tmp;
          tmp = C->fEp; C->fEp = fE;     fE = tmp;
          tmp = C->fIp; C->fIp = fI;     fI = tmp; }
        if (wrecSteps > 0 && (srel % wrecSteps == 0)){ double tw = now_s(); long long ridx = srel / wrecSteps; if (ridx < nrec) DO_WREC(ridx); t_wrec += now_s() - tw; }
    }
    pool_stop();
    if (loop_err) mexErrMsgIdAndTxt("lkd:stream", "test exp stream exhausted");
    if (verbose) mexPrintf("lkd_core timing: normalize %.2fs  phaseA %.2fs  phaseB %.2fs  wrec %.2fs | E spikes %.0f, I spikes %.0f, LTP cell-steps %.0f\n", t_norm, t_A, t_B, t_wrec, n_Esp, n_Isp, n_ltp);

    /* copy latest buffers back into the output struct's arrays if the pointers rolled */
    if (C->tro != trace_S) memcpy(trace_S, C->tro, N * sizeof(double));
    if (C->uo != u_S) memcpy(u_S, C->uo, N * sizeof(double));
    if (C->xo != x_S) memcpy(x_S, C->xo, N * sizeof(double));
    if (C->fEp != fE_S) memcpy(fE_S, C->fEp, N * sizeof(double));
    if (C->fIp != fI_S) memcpy(fI_S, C->fIp, N * sizeof(double));
    *ttp = (double)(tt0 + nsteps);

    const char *rf[] = { "raster", "Ecount", "Icount", "Acount", "Wrec", "bin_ms", "tstart" };
    plhs[1] = mxCreateStructMatrix(1, 1, 7, rf);
    mxArray *Rm = mxCreateDoubleMatrix(2, raster.n / 2, mxREAL);
    if (raster.n) memcpy(mxGetPr(Rm), raster.d, raster.n * sizeof(double));
    if (raster.d) mxFree(raster.d);
    mxSetField(plhs[1], 0, "raster", Rm);   /* 2 x nspikes: [neuron; time] */
    mxSetField(plhs[1], 0, "Ecount", Ecnt); mxSetField(plhs[1], 0, "Icount", Icnt);
    mxSetField(plhs[1], 0, "Acount", Acnt); mxSetField(plhs[1], 0, "Wrec", Wrec);
    mxSetField(plhs[1], 0, "bin_ms", mxCreateDoubleScalar(bin_ms));
    mxSetField(plhs[1], 0, "tstart", mxCreateDoubleScalar(tstart));

    for (int k = 0; k < NCHUNK; k++) mxFree(C->clist[k]);
    /* free scratch buffers: whichever of {trace_S,trn} is not the S array */
    mxFree(C->tro == trace_S ? C->trn : C->tro);
    mxFree(C->uo == u_S ? C->un : C->uo);
    mxFree(C->xo == x_S ? C->xn : C->xo);
    mxFree(C->fEp == fE_S ? fE : C->fEp); mxFree(C->fIp == fI_S ? fI : C->fIp);
    mxFree(ltp_list); mxFree(C->flag); mxFree(nEin); mxFree(rp); mxFree(rpost); mxFree(reid); mxFree(mA); mxFree(mB); mxFree(C);
}
