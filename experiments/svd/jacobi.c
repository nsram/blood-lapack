// Standalone Linux control. Time two native thin SVD drivers without SIGPROF,
// input packing, workspace queries, allocation or input restoration.
#define _POSIX_C_SOURCE 200809L
#include <float.h>
#include <inttypes.h>
#include <lapacke.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern int openblas_get_num_threads(void);

static int64_t ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) exit(2);
    return INT64_C(1000000000)*t.tv_sec + t.tv_nsec;
}

static lapack_int factor(int jacobi, int m, int n, double *a, double *s, double *u,
                         double *v, double *work, lapack_int len, lapack_int *iw) {
    if (jacobi)
        return LAPACKE_dgesvj_work(LAPACK_COL_MAJOR, 'G', 'U', 'V', m, n, a, m, s, n, v, n, work, len);
    return LAPACKE_dgesdd_work(LAPACK_COL_MAJOR, 'S', m, n, a, m, s, u, m, v, n, work, len, iw);
}

// As in tests/shared/src/svd_grid.blood. Arrays here are column-major.
static void check(int m, int n, const double *raw, const double *s, const double *u,
                  const double *vt) {
    double err = 0, mass = 0, l = 0, r = 0;
    for (int j = 0; j < n; ++j) {
        if (!isfinite(s[j]) || s[j] < 0 || (j && s[j] > s[j-1])) exit(6);
        for (int i = 0; i < m; ++i) {
            double x = 0, y = raw[i+j*m];
            for (int k = 0; k < n; ++k) x += u[i+k*m]*s[k]*vt[k+j*n];
            err += (x-y)*(x-y);
            mass += y*y;
        }
        for (int i = 0; i < n; ++i) {
            double x = (i == j ? -1 : 0), y = x;
            for (int k = 0; k < m; ++k) x += u[k+i*m]*u[k+j*m];
            for (int k = 0; k < n; ++k) y += vt[i+k*n]*vt[j+k*n];
            l += x*x;
            r += y*y;
        }
    }
    double limit = 50.0*m*DBL_EPSILON;
    if (!(sqrt(err/mass) <= limit && sqrt(l/n) <= limit && sqrt(r/n) <= limit)) exit(7);
    printf(",\"reconstruction\":%.17g,\"left\":%.17g,\"right\":%.17g", sqrt(err/mass), sqrt(l/n), sqrt(r/n));
}

static void run(int m, int n) {
    size_t bytes = (size_t)m*n*sizeof(double);
    double *a = malloc(bytes), *raw = malloc(bytes), *u = malloc(bytes);
    double *s = malloc(n*sizeof(*s)), *v = malloc(n*n*sizeof(*v));
    lapack_int *iw = malloc(8*n*sizeof(*iw));
    if (!a || !raw || !u || !s || !v || !iw) exit(3);
    // contract.qr_design(m,n,false) is also the Blood SVD timing input.
    uint64_t state = 2411;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            state = (48271*state) % 2147483647;
            double val = (state%1025)/512.0-1.0 + (i == j ? 2.0 : 0.0);
            raw[i+j*m] = j%7 == 1 ? 4.0*val : val;
        }
    }
    for (int round = 0; round < 4; ++round) {
        for (int pos = 0; pos < 2; ++pos) {
            int jacobi = (pos+round)%2;
            double q = 0;
            memcpy(a, raw, bytes);
            if (factor(jacobi, m, n, a, s, u, v, &q, -1, iw) ||
                !isfinite(q) || q < 1 || q > INT32_MAX || q != (int)q) exit(4);
            int len = (int)q;
            double *work = malloc(len*sizeof(*work));
            if (!work) exit(3);
            int64_t times[11];
            for (int t = -3; t < 11; ++t) {
                memcpy(a, raw, bytes);
                int64_t start = ns();
                int rc = factor(jacobi, m, n, a, s, u, v, work, len, iw);
                int64_t elapsed = ns()-start;
                if (rc || elapsed <= 0 || !(s[n-1] >= 0.0) || !isfinite(s[0])) exit(5);
                if (t >= 0) times[t] = elapsed;
            }
            printf("{\"driver\":\"%s\",\"m\":%d,\"n\":%d,\"round\":%d,\"lwork\":%d,",
                   jacobi ? "DGESVJ" : "DGESDD", m, n, round+1, len);
            printf("\"times_ns\":[");
            for (int t = 0; t < 11; ++t) printf("%s%" PRId64, t ? "," : "", times[t]);
            printf("]");
            if (jacobi) {
                // A holds U. Convert V to VT and apply WORK(1) to SVA.
                for (int i = 0; i < n; ++i) {
                    s[i] *= work[0];
                    for (int j = i+1; j < n; ++j) {
                        double tmp = v[i+j*n];
                        v[i+j*n] = v[j+i*n];
                        v[j+i*n] = tmp;
                    }
                }
                printf(",\"scale\":%.17g,\"sweeps\":%.0f", work[0], work[3]);
            }
            check(m, n, raw, s, jacobi ? a : u, v);
            puts("}");
            free(work);
        }
    }
    free(iw);
    free(v);
    free(s);
    free(u);
    free(raw);
    free(a);
}

int main(void) {
    if (openblas_get_num_threads() != 1) return 1;
    run(128, 32);
    run(64, 64);
    run(128, 128);
    run(256, 256);
    return 0;
}
