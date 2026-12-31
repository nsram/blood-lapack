// Linux timing control for the f64 reference Cholesky loop, not a library backend.
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) abort();
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

// Keep both storage orders and the dynamic stride, as in dpotrf_ref.
// CHECK_INDICES is a sensitivity control, not a model of Blood's compiler.
__attribute__((noinline))
int factor(int upper, size_t n, double *a, size_t len, size_t ld) {
    if (!n) return 0;
    if (ld < n || ld > INT32_MAX/n || len < (n-1)*ld+n) return -1;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = upper ? i : 0; j < (upper ? n : i+1); ++j)
            if (!isfinite(a[i*ld+j])) return -2;
    size_t rs = upper ? 1 : ld, cs = upper ? ld : 1;
    for (size_t i = 0; i < n; ++i) {
        size_t row = i*rs;
        for (size_t j = 0; j <= i; ++j) {
            size_t at = row+j*cs;
            double t = a[at];
            for (size_t k = 0; k < j; ++k) {
#ifdef CHECK_INDICES
                if (row+k*cs >= len || j*rs+k*cs >= len) return -3;
#endif
                t -= a[row+k*cs] * a[j*rs+k*cs];
            }
            if (!isfinite(t)) return -4;
            if (i == j) {
                if (t <= 0) return (int)i+1;
                a[at] = sqrt(t);
            } else {
                double value = t / a[j*rs+j*cs];
                if (!isfinite(value)) return -4;
                a[at] = value;
            }
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    size_t n = strtoul(argv[1], NULL, 10);
    if (n < 1 || n > 1024) return 1;
    size_t bytes = n*n*sizeof(double);
    double *raw = malloc(bytes), *a = malloc(bytes);
    if (!raw || !a) return 2;
    uint64_t state = 7661;
    for (size_t i = 0; i < n; ++i) {
        raw[i*n+i] = 1.0 + n/2.0;
        for (size_t j = 0; j < i; ++j) {
            state = (48271*state) % 2147483647;
            raw[i*n+j] = raw[j*n+i] = (state%257)/256.0 - 0.5;
        }
    }
    int bits = strcmp(argv[2], "bits") == 0;
    uint64_t times[14];
    for (int trial = 0; trial < (bits ? 1 : 14); ++trial) {
        memcpy(a, raw, bytes);
        uint64_t start = now_ns();
        int info = factor(0, n, a, n*n, n);
        times[trial] = now_ns()-start;
        if (info || !(a[n*n-1] > 0)) return 3;
    }
    if (bits) {
        if (fwrite(a, 1, bytes, stdout) != bytes) return 4;
    } else {
        for (int trial = 3; trial < 14; ++trial)
            printf("%c%llu", trial == 3 ? '[' : ',', (unsigned long long)times[trial]);
        puts("]");
    }
    free(a);
    free(raw);
    return 0;
}
