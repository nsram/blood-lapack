/* Optional standalone LAPACKE diagnostic. No Blood dependency.
   Build with cc -std=c11 tools/probe_subnormal.c -llapacke -o probe */
#include <lapacke.h>
#include <stdio.h>

int main(void) {
    lapack_int piv[2] = {0, 0};
    const double t = 0x1p-1073;
    float s[2] = {0x1p-148f, 0x1p-149f};
    double d[2] = {t, 0x1p-1074};
    double a[4] = {t, 0x1p-1074, 0, t};
    double b[2] = {t, t};
    lapack_int is = LAPACKE_sgetrf_work(LAPACK_COL_MAJOR, 2, 1, s, 2, piv);
    lapack_int id = LAPACKE_dgetrf_work(LAPACK_COL_MAJOR, 2, 1, d, 2, piv);
    lapack_int ig = LAPACKE_dgesv_work(LAPACK_COL_MAJOR, 2, 1, a, 2, piv, b, 2);
    printf("SGETRF info=%d L21=%.9g (expected 0.5)\n", (int)is, s[1]);
    printf("DGETRF info=%d L21=%.17g (expected 0.5)\n", (int)id, d[1]);
    printf("DGESV  info=%d X=[%.17g, %.17g] (expected [1, 0.5])\n",
           (int)ig, b[0], b[1]);
    return is || id || ig || s[1] != 0.5f || d[1] != 0.5 || b[0] != 1 || b[1] != 0.5;
}
