/* Standalone test of two finite Householder reflectors at large scale.
   cc -std=c11 tools/probe_qr_range.c -llapacke -lm -o /tmp/qr-range */
#include <lapacke.h>
#include <math.h>
#include <stdio.h>

int main(void) {
    double d[2] = {1e308, 1e308}, td[1] = {0}, wd[128];
    float s[2] = {2e38f, 2e38f}, ts[1] = {0}, ws[128];
    lapack_int id = LAPACKE_dgeqrf_work(LAPACK_COL_MAJOR, 2, 1, d, 2, td, wd, 128);
    lapack_int is = LAPACKE_sgeqrf_work(LAPACK_COL_MAJOR, 2, 1, s, 2, ts, ws, 128);
    printf("DGEQRF info=%d R=%.17g tail=%.17g tau=%.17g\n", (int)id, d[0], d[1], td[0]);
    printf("SGEQRF info=%d R=%.9g tail=%.9g tau=%.9g\n", (int)is, s[0], s[1], ts[0]);
    double tail = sqrt(2.0) - 1.0, tau = 1.0 + 1.0 / sqrt(2.0);
    return id || is || !(fabs(td[0]-tau) < 1e-14 && fabs(d[1]-tail) < 1e-14 &&
                         fabs(ts[0]-tau) < 1e-6 && fabs(s[1]-tail) < 1e-6 &&
                         fabs(d[0]/1e308+sqrt(2.0)) < 1e-14 && fabs(s[0]/2e38+sqrt(2.0)) < 1e-6);
}
