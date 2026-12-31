// Linux x86-64. Sample only the calling process, only during the selected LAPACK
// call. DGESVJ is a direct comparator. Resolve addresses outside the handler.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <lapacke.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <ucontext.h>

extern int32_t blapack_dpotrf(int32_t, int32_t, double *, int32_t);
extern int32_t blapack_dgetrf(int32_t, int32_t, double *, int32_t *);
extern int32_t blapack_dgeqrf(int32_t, int32_t, double *, double *, double *, int32_t);
extern int32_t blapack_dgeqp3(int32_t, int32_t, double *, int32_t *, double *, double *, int32_t);
extern int32_t blapack_dgesdd(int32_t, int32_t, double *, double *, double *, double *,
                               double *, int32_t, int32_t *);
extern int32_t blapack_dsyevd(int32_t, int32_t, double *, double *, double *, int32_t, int32_t *, int32_t);
extern const char *openblas_get_config(void);
extern const char *openblas_get_corename(void);
extern int openblas_get_num_threads(void);

enum { capacity = 32768 };
static _Atomic(uintptr_t) pcs[capacity];
static volatile sig_atomic_t inside, used;

static void sample(int signal, siginfo_t *info, void *context) {
    (void)signal;
    (void)info;
    if (inside && used < capacity) {
        const ucontext_t *state = context;
        atomic_store_explicit(&pcs[used], (uintptr_t)state->uc_mcontext.gregs[REG_RIP], memory_order_relaxed);
        used++;
    }
}

static int qr_call(int32_t n, double *a, int32_t *piv, double *tau, double *work, int32_t len) {
    return piv ? blapack_dgeqp3(n, n, a, piv, tau, work, len)
               : blapack_dgeqrf(n, n, a, tau, work, len);
}

// Use the package bridge for DGESDD. Only this experiment calls DGESVJ.
// DGESVJ writes U over A, and V instead of VT.
static int svd_call(int jacobi, int32_t n, double *a, double *s, double *u, double *v,
                    double *work, int32_t len, int32_t *iw) {
    if (jacobi)
        return LAPACKE_dgesvj_work(LAPACK_COL_MAJOR, 'G', 'U', 'V', n, n, a, n, s, n, v, n, work, len);
    return blapack_dgesdd(n, n, a, s, u, v, work, len, iw);
}

// Only this experiment calls the conventional QR/QL driver DSYEV.
static int eigen_call(int classic, int vectors, int32_t n, double *a, double *w,
                      double *work, int32_t len, int32_t *iw, int32_t ilen) {
    if (classic)
        return LAPACKE_dsyev_work(LAPACK_COL_MAJOR, 'V', 'L', n, a, n, w, work, len);
    return blapack_dsyevd(vectors, n, a, w, work, len, iw, ilen);
}

int main(int argc, char **argv) {
    int lu = argc == 4 && strcmp(argv[3], "lu") == 0;
    int pivoted = argc == 4 && strcmp(argv[3], "geqp3") == 0;
    int qr = pivoted || (argc == 4 && strcmp(argv[3], "geqrf") == 0);
    int jacobi = argc == 4 && strcmp(argv[3], "gesvj") == 0;
    int svd = jacobi || (argc == 4 && strcmp(argv[3], "gesdd") == 0);
    int classic = argc == 4 && strcmp(argv[3], "syev-vectors") == 0;
    int vectors = classic || (argc == 4 && strcmp(argv[3], "syevd-vectors") == 0);
    int eigen = vectors || (argc == 4 && strcmp(argv[3], "syevd-values") == 0);
    if ((argc != 3 && !lu && !qr && !svd && !eigen) || openblas_get_num_threads() != 1 ||
        !atomic_is_lock_free(&pcs[0])) return 1;
    long n = strtol(argv[1], NULL, 10), reps = strtol(argv[2], NULL, 10);
    if (n < 1 || n > 4096 || reps < 1 || reps > 50000) return 2;
    size_t bytes = (size_t)n*n*sizeof(double);
    double *a = malloc(bytes), *raw = malloc(bytes);
    int32_t *piv = (lu || pivoted) ? calloc((size_t)n, sizeof(*piv)) : NULL;
    double *tau = qr ? malloc((size_t)n*sizeof(*tau)) : NULL, *work = NULL;
    int32_t len = 0, ilen = 0;
    if (!a || !raw || ((lu || pivoted) && !piv) || (qr && !tau)) return 3;
    double *s = (svd || eigen) ? malloc(n*sizeof(*s)) : NULL, *v = svd ? malloc(bytes) : NULL;
    double *u = svd && !jacobi ? malloc(bytes) : NULL;
    int32_t *iw = svd && !jacobi ? malloc(8*n*sizeof(*iw)) : NULL;
    if (svd && (!s || !v || (!jacobi && (!u || !iw)))) return 3;
    uint64_t state = (qr || svd) ? 2411 : 7661;
    // For the eigenvalue modes feed the exact column-major lower triangle from
    // experiments/eigen/native.c. The n by n buffer has zeros above it.
    if (eigen && (n < 2 || !s || fread(raw, 1, bytes, stdin) != bytes)) return 3;
    for (long i = 0; !eigen && i < n; ++i) {
        if (qr || svd) {
            // contract.qr_design(n,n,false), stored column-major.
            for (long j = 0; j < n; ++j) {
                state = (48271*state) % 2147483647;
                double v = (state%1025)/512.0-1.0 + (i == j ? 2.0 : 0.0);
                raw[i+j*n] = j%7 == 1 ? 4.0*v : v;
            }
            continue;
        }
        if (lu) {
            // Same pivoting input as contract.lu_design, stored column-major.
            for (long j = 0; j < n; ++j) {
                state = (48271*state) % 2147483647;
                raw[i+j*n] = (state%257)/256.0-0.5 + (j == (i+1)%n ? 1.0+n/2.0 : 0.0);
            }
            continue;
        }
        raw[i*n+i] = 1.0+n/2.0;
        for (long j = 0; j < i; ++j) {
            state = (48271*state) % 2147483647;
            raw[i*n+j] = raw[j*n+i] = (state%257)/256.0-0.5;
        }
    }
    if (eigen) {
        double query = 0.0;
        ilen = 1;
        if (eigen_call(classic, vectors, n, raw, s, &query, -1, &ilen, -1) ||
            !isfinite(query) || query < 1 || query > INT32_MAX || query != (int32_t)query || ilen < 1)
            return 7;
        len = (int32_t)query;
        work = malloc((size_t)len*sizeof(*work));
        iw = malloc((size_t)ilen*sizeof(*iw));
        if (!work || !iw) return 3;
        fprintf(stderr, "%s lwork=%d, liwork=%d, threads=%d\n", argv[3], len, ilen, openblas_get_num_threads());
    } else if (qr || svd) {
        double query = 0.0;
        int rc = svd ? svd_call(jacobi, (int32_t)n, raw, s, u, v, &query, -1, iw)
                     : qr_call((int32_t)n, raw, piv, tau, &query, -1);
        if (rc || !isfinite(query) ||
            query < 1 || query > INT32_MAX || query != (int32_t)query) return 7;
        len = (int32_t)query;
        work = malloc((size_t)len*sizeof(*work));
        if (!work) return 3;
        fprintf(stderr, "%s lwork=%d, threads=%d\n", argv[3], len, openblas_get_num_threads());
    }
    fprintf(stderr, "%s, core %s, n=%ld, calls=%ld\n", openblas_get_config(), openblas_get_corename(), n, reps);
    struct sigaction sa = { .sa_flags = SA_SIGINFO, .sa_sigaction = sample };
    sigemptyset(&sa.sa_mask);
    struct itimerval timer = { {0, 1000}, {0, 1000} }, off = {0};
    if (sigaction(SIGPROF, &sa, NULL) || setitimer(ITIMER_PROF, &timer, NULL)) return 4;
    for (long i = 0; i < reps; ++i) {
        memcpy(a, raw, bytes);
        if (pivoted) memset(piv, 0, (size_t)n*sizeof(*piv));
        inside = 1;
        int rc = eigen ? eigen_call(classic, vectors, n, a, s, work, len, iw, ilen)
               : svd ? svd_call(jacobi, (int32_t)n, a, s, u, v, work, len, iw)
               : qr ? qr_call((int32_t)n, a, piv, tau, work, len)
               : lu ? blapack_dgetrf((int32_t)n, (int32_t)n, a, piv)
                    : blapack_dpotrf(1, (int32_t)n, a, (int32_t)n);
        inside = 0;
        if (rc) return 5;
        if (eigen) {
            for (long j = 0; j < n; ++j)
                if (!isfinite(s[j]) || (j && s[j] < s[j-1])) return 5;
        } else if (svd) {
            if (!isfinite(s[0]) || !(s[n-1] >= 0.0)) return 5;
        } else if (qr ? !isfinite(a[n*n-1]) : lu ? piv[n-1] != n : !(a[n*n-1] > 0)) return 5;
    }
    if (setitimer(ITIMER_PROF, &off, NULL) || used == 0 || used == capacity) return 6;
    for (int i = 0; i < used; ++i) {
        Dl_info d;
        uintptr_t pc = atomic_load_explicit(&pcs[i], memory_order_relaxed);
        int found = dladdr((const void *)pc, &d);
        if (found && d.dli_sname) puts(d.dli_sname);
        else if ((qr || svd || eigen) && found && d.dli_fname) {
            // Hidden GEMV helpers have no dynamic symbol. Preserve the
            // module-relative address for offline inspection of this build.
            const char *name = strrchr(d.dli_fname, '/');
            printf("%s+0x%lx\n", name ? name+1 : d.dli_fname, (unsigned long)(pc-(uintptr_t)d.dli_fbase));
        } else puts("unresolved");
    }
    free(iw);
    free(u);
    free(v);
    free(s);
    free(work);
    free(tau);
    free(piv);
    free(a);
    free(raw);
    return 0;
}
