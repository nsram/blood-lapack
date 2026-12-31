// Linux f64 timing control for experiments/eigen/native.md. LAPACKE LP64.
// Use -ffp-contract=off to match the Blood benchmark input.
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

static double eigenvalue(int i, int n) { return 4.0*i/n-1.75; }

// contract.eigen_dense(n, eigen_spectrum(n,0)), in native bridge layout.
static double *matrix(int n) {
    double *w = malloc(n*sizeof(*w));
    double *h = malloc(n*n*sizeof(*h)), *a = calloc(n*n, sizeof(*a));
    if (!w || !h || !a) exit(3);
    double mass = 0;
    for (int i = 0; i < n; ++i) {
        w[i] = ((7*i+3)%11)-5.5;
        mass += w[i]*w[i];
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            h[i*n+j] = (i==j) - 2.0*w[i]*w[j]/mass;
    uint64_t seed = 2411;
    for (int r = 0; r < 8; ++r) {
        for (int p = 0; p < n; ++p) {
            seed = (48271*seed)%2147483647;
            int q = seed%n;
            if (p==q) continue;
            for (int j = 0; j < n; ++j) {
                double x = h[p*n+j], y = h[q*n+j];
                h[p*n+j] = 0.8*x-0.6*y;
                h[q*n+j] = 0.6*x+0.8*y;
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = 0;
            for (int k = 0; k < n; ++k) sum += h[i*n+k]*eigenvalue(k,n)*h[j*n+k];
            a[i+j*n] = sum;
        }
    }
    free(h);
    free(w);
    return a;
}

static void check(int n, const double *a, const double *w, const double *q) {
    double mass = 0, err = 0, res = 0, orth = 0;
    for (int i = 0; i < n; ++i) {
        if (!isfinite(w[i]) || (i && w[i] < w[i-1])) exit(6);
        double d = eigenvalue(i,n);
        mass += d*d;
        err += (d-w[i])*(d-w[i]);
        if (!q) continue;
        for (int j = 0; j < n; ++j) {
            double x = 0, y = 0;
            for (int k = 0; k < n; ++k) {
                x += a[i>=k ? i+k*n : k+i*n]*q[k+j*n];
                y += q[k+i*n]*q[k+j*n];
            }
            x -= q[i+j*n]*w[j];
            y -= (i==j);
            res += x*x;
            orth += y*y;
        }
    }
    double limit = 50*n*DBL_EPSILON;
    if (!(sqrt(err/mass)<=limit && sqrt(res/mass)<=limit && sqrt(orth/n)<=limit)) exit(7);
    printf(",\"spectrum\":%.17g", sqrt(err/mass));
    if (q) printf(",\"residual\":%.17g,\"orthogonality\":%.17g", sqrt(res/mass), sqrt(orth/n));
}

enum { driver, split, qr };
enum { warm = 3, reps = 11 };

static int query_length(double value) {
    if (!isfinite(value) || value < 1 || value > INT32_MAX || value != (int)value) exit(4);
    return (int)value;
}

// Time the full driver and a separate replay of its major phases. Replay
// targets this ordinary-scale input only. It omits driver scaling and copyout.
static void run(const double *raw, int n, int vectors, int mode, int round) {
    const int col = LAPACK_COL_MAJOR;
    char job = vectors ? 'V' : 'N';
    size_t bytes = n*n*sizeof(double);
    double *a = malloc(bytes), *d = malloc(n*sizeof(*d)), ask = 0;
    lapack_int ilen = 1;
    if (!a || !d) exit(3);
    memcpy(a,raw,bytes);
    int rc = mode==qr ? LAPACKE_dsyev_work(col,job,'L',n,a,n,d,&ask,-1)
                      : LAPACKE_dsyevd_work(col,job,'L',n,a,n,d,&ask,-1,&ilen,-1);
    if (rc || ilen < 1) exit(4);
    int len = query_length(ask);
    double *work = malloc(len*sizeof(*work));
    lapack_int *iw = malloc(ilen*sizeof(*iw));
    if (!work || !iw) exit(3);
    if (mode==split && len < 2*n+(vectors ? n*n : 0)+1) exit(4);
    int64_t times[3][reps];
    double *q = vectors ? a : NULL;
    for (int r = -warm; r < reps; ++r) {
        memcpy(a,raw,bytes);
        int64_t t0 = ns();
        if (mode != split) {
            rc = mode==qr ? LAPACKE_dsyev_work(col,job,'L',n,a,n,d,work,len)
                          : LAPACKE_dsyevd_work(col,job,'L',n,a,n,d,work,len,iw,ilen);
            int64_t elapsed = ns()-t0;
            if (rc) exit(5);
            if (r>=0) times[0][r] = elapsed;
        } else {
            double *e = work, *tau = work+n, *z = work+2*n;
            if (LAPACKE_dsytrd_work(col,'L',n,a,n,d,e,tau,z,len-2*n)) exit(5);
            int64_t t1 = ns();
            if (vectors) {
                double *scratch = z+n*n;
                int free_len = len-2*n-n*n;
                if (LAPACKE_dstedc_work(col,'I',n,d,e,z,n,scratch,free_len,iw,ilen)) exit(5);
                int64_t t2 = ns();
                if (LAPACKE_dormtr_work(col,'L','L','N',n,n,a,n,tau,z,n,scratch,free_len)) exit(5);
                int64_t t3 = ns();
                if (r>=0) { times[1][r] = t2-t1; times[2][r] = t3-t2; }
                q = z;
            } else {
                if (LAPACKE_dsterf_work(n,d,e)) exit(5);
                int64_t t2 = ns();
                if (r>=0) times[1][r] = t2-t1;
            }
            if (r>=0) times[0][r] = t1-t0;
        }
    }
    printf("{\"round\":%d,\"n\":%d,\"job\":\"%c\",\"lwork\":%d,\"liwork\":%d",
           round+1,n,job,len,(int)ilen);
    check(n,raw,d,q);
    const char *keys[] = {mode==driver ? "DSYEVD" : mode==qr ? "DSYEV" : "DSYTRD",
                          vectors ? "DSTEDC" : "DSTERF", "DORMTR"};
    printf(",\"times_ns\":{");
    for (int k = 0; k < (mode==split ? 2+vectors : 1); ++k) {
        printf("%s\"%s\":[",k ? "," : "",keys[k]);
        for (int i = 0; i < reps; ++i) printf("%s%" PRId64, i ? "," : "", times[k][i]);
        printf("]");
    }
    puts("}}");
    free(iw);
    free(work);
    free(a);
    free(d);
}

int main(int argc, char **argv) {
    if ((argc!=2 && argc!=3) || openblas_get_num_threads()!=1) return 1;
    int n = atoi(argv[1]);
    if (n<2 || n>1024) return 1;
    double *raw = matrix(n);
    if (argc==3) {
        int ok = strcmp(argv[2],"--input")==0 && fwrite(raw,sizeof(*raw),n*n,stdout)==(size_t)n*n;
        free(raw);
        return ok ? 0 : 1;
    }
    for (int r = 0; r < 6; ++r) {
        for (int j = 0; j < 2; ++j) {
            int vectors = (r+j)%2;
            for (int k = 0; k < 3; ++k) run(raw,n,vectors,(r+k)%3,r);
        }
    }
    free(raw);
    return 0;
}
