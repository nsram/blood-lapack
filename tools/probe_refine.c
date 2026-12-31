/* Standalone POSIX LAPACKE comparison. No Blood linkage.
   cc -std=c11 -O3 tools/probe_refine.c -llapacke -lm -o /tmp/ir
   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /tmp/ir */
#define _POSIX_C_SOURCE 200809L
#include <lapacke.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static uint64_t ns(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now)) exit(2);
    return (uint64_t)now.tv_sec * 1000000000U + now.tv_nsec;
}

static double known(int i, int j) {
    return ((7*i + 3*j) % 11 - 5) / 4.0;
}

/* Same dyadic inputs as the Blood timing client. */
static void design(double *a, double *b, int n, int r, int spd) {
    uint64_t seed = 7661;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < (spd ? i : n); ++j) {
            seed = (48271*seed) % 2147483647;
            a[i*n+j] = (seed % 257) / 256.0 - 0.5;
            if (spd) a[j*n+i] = a[i*n+j];
        }
        if (spd) a[i*n+i] = 1.0 + n/2.0;
        else a[i*n+(i+1)%n] += 1.0 + n/2.0;
    }
    for (int i = 0; i < n; ++i) {
        for (int col = 0; col < r; ++col) {
            double sum = 0;
            for (int j = 0; j < n; ++j) sum += a[i*n+j]*known(j,col);
            b[i*r+col] = sum;
        }
    }
}

static void measure(int n, int r, int spd) {
    double *a = malloc(n*n*sizeof *a), *b = malloc(n*r*sizeof *b);
    double *f = malloc(n*n*sizeof *f), *rhs = malloc(n*r*sizeof *rhs);
    double *x = malloc(n*r*sizeof *x), *answer = malloc(n*r*sizeof *answer);
    lapack_int *pivot = malloc(n*sizeof *pivot);
    if (!a || !b || !f || !rhs || !x || !answer || !pivot) exit(2);
    design(a,b,n,r,spd);
    printf("{\"driver\":\"%s\",\"n\":%d,\"nrhs\":%d,\"times_ns\":[",
           spd ? "dsposv" : "dsgesv", n, r);
    lapack_int iter = 0, first = 0;
    double worst = 0;
    for (int trial = 0; trial < 14; ++trial) {
        uint64_t start = ns();
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) f[j*n+i] = a[i*n+j];
            for (int j = 0; j < r; ++j) rhs[j*n+i] = b[i*r+j];
        }
        lapack_int info = spd
            ? LAPACKE_dsposv(LAPACK_COL_MAJOR,'L',n,r,f,n,rhs,n,x,n,&iter)
            : LAPACKE_dsgesv(LAPACK_COL_MAJOR,n,r,f,n,pivot,rhs,n,x,n,&iter);
        if (info) { fprintf(stderr,"INFO=%d\n",(int)info); exit(1); }
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < r; ++j) answer[i*r+j] = x[j*n+i];
        uint64_t elapsed = ns()-start;
        if (trial == 0) first = iter;
        if (first != iter) { fprintf(stderr,"ITER changed\n"); exit(1); }
        double error = 0, mass = 0;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < r; ++j) {
                double value = known(i,j), diff = answer[i*r+j]-value;
                error += diff*diff;
                mass += value*value;
            }
        }
        double rel = sqrt(error/mass);
        if (!isfinite(rel) || rel > 50*n*0x1p-52) { fprintf(stderr, "relative error %.17g\n",rel); exit(1); }
        if (rel > worst) worst = rel;
        if (trial >= 3) printf("%s%llu",trial==3 ? "" : ",",(unsigned long long)elapsed);
    }
    printf("],\"iter\":%d,\"forward\":%.17g}\n",(int)iter,worst);
    free(a); free(b); free(f); free(rhs); free(x); free(answer); free(pivot);
}

int main(void) {
    int sizes[] = {32,128,256};
    for (int spd = 0; spd < 2; ++spd)
        for (int k = 0; k < 3; ++k)
            for (int r = 1; r <= 4; r *= 4)
                measure(sizes[k],r,spd);
    return 0;
}
