/* Independent LAPACKE check of a cutoff-sensitive two-column system.
   cc -std=c11 tools/probe_rank.c -llapacke -o /tmp/probe-rank */
#include <lapacke.h>
#include <stdio.h>

int main(void) {
    double a[] = {1, 1, 0, 1.5e-6}, b[] = {0, 1.5e-6};
    double c[] = {1, 1, 0, 1.5e-6}, d[] = {0, 1.5e-6}, s[2];
    lapack_int piv[] = {0, 0}, rank_q = -1, rank_s = -1;
    lapack_int q = LAPACKE_dgelsy(LAPACK_ROW_MAJOR, 2, 2, 1, a, 2, b, 1, piv, 1e-6, &rank_q);
    lapack_int r = LAPACKE_dgelsd(LAPACK_ROW_MAJOR, 2, 2, 1, c, 2, d, 1, s, 1e-6, &rank_s);
    if (q || r) {
        fprintf(stderr, "DGELSY INFO=%d, DGELSD INFO=%d\n", (int)q, (int)r);
        return 1;
    }
    printf("DGELSY rank=%d x=(%.17g,%.17g)\n", (int)rank_q, b[0], b[1]);
    printf("DGELSD rank=%d x=(%.17g,%.17g) ratio=%.17g\n", (int)rank_s, d[0], d[1], s[1]/s[0]);
    return 0;
}
