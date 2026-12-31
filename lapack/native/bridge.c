/* For Cholesky, the input is row-major. Its transposed view is column-major with the same
   leading dimension. Swap UPLO so LAPACK uses precisely the requested bytes. */
#include <stdint.h>
#if defined(__APPLE__)
#  define ACCELERATE_NEW_LAPACK
#  include <Accelerate/Accelerate.h>
typedef __LAPACK_int blapack_int;
#else
#  include <lapacke.h>
typedef lapack_int blapack_int;
#endif

_Static_assert(sizeof(blapack_int) == sizeof(int32_t), "blood-lapack requires 32-bit LAPACK integers");

int32_t blapack_spotrf(int32_t lower, int32_t n, float *a, int32_t ld) {
    char uplo = lower ? 'U' : 'L';
#if defined(__APPLE__)
    blapack_int order = n, stride = ld, info = 0;
    spotrf_(&uplo, &order, a, &stride, &info);
    return info;
#else
    return LAPACKE_spotrf_work(LAPACK_COL_MAJOR, uplo, n, a, ld);
#endif
}

int32_t blapack_dpotrf(int32_t lower, int32_t n, double *a, int32_t ld) {
    char uplo = lower ? 'U' : 'L';
#if defined(__APPLE__)
    blapack_int order = n, stride = ld, info = 0;
    dpotrf_(&uplo, &order, a, &stride, &info);
    return info;
#else
    return LAPACKE_dpotrf_work(LAPACK_COL_MAJOR, uplo, n, a, ld);
#endif
}

/* Only the RHS is packed, by the caller. The transposed factor view swaps
   UPLO exactly as in POTRF. POTRS never modifies A. The legacy Fortran
   declaration can omit const on its input. */
int32_t blapack_spotrs(int32_t lower, int32_t n, int32_t nrhs,
                        const float *a, int32_t lda, float *rhs) {
    char uplo = lower ? 'U' : 'L';
#if defined(__APPLE__)
    blapack_int order = n, columns = nrhs, stride = lda, info = 0;
    spotrs_(&uplo, &order, &columns, (float *)a, &stride, rhs, &order, &info);
    return info;
#else
    return LAPACKE_spotrs_work(LAPACK_COL_MAJOR, uplo, n, nrhs, a, lda, rhs, n);
#endif
}

int32_t blapack_dpotrs(int32_t lower, int32_t n, int32_t nrhs,
                        const double *a, int32_t lda, double *rhs) {
    char uplo = lower ? 'U' : 'L';
#if defined(__APPLE__)
    blapack_int order = n, columns = nrhs, stride = lda, info = 0;
    dpotrs_(&uplo, &order, &columns, (double *)a, &stride, rhs, &order, &info);
    return info;
#else
    return LAPACKE_dpotrs_work(LAPACK_COL_MAJOR, uplo, n, nrhs, a, lda, rhs, n);
#endif
}

/* LU has no symmetry shortcut. Blood supplies dense column-major buffers
   with leading dimensions m (GETRF) or n (GETRS/GESV) and LP64 pivots. */
int32_t blapack_sgetrf(int32_t m, int32_t n, float *a, blapack_int *piv) {
#if defined(__APPLE__)
    blapack_int rows = m, cols = n, lda = m, info = 0;
    sgetrf_(&rows, &cols, a, &lda, piv, &info);
    return info;
#else
    return LAPACKE_sgetrf_work(LAPACK_COL_MAJOR, m, n, a, m, piv);
#endif
}

int32_t blapack_sgetrs(int32_t trans, int32_t n, int32_t r, const float *a,
                        const blapack_int *piv, float *b) {
    char op = trans ? 'T' : 'N';
#if defined(__APPLE__)
    blapack_int order = n, cols = r, lda = n, ldb = n, info = 0;
    sgetrs_(&op, &order, &cols, (float *)a, &lda, (blapack_int *)piv, b, &ldb, &info);
    return info;
#else
    return LAPACKE_sgetrs_work(LAPACK_COL_MAJOR, op, n, r, a, n, piv, b, n);
#endif
}

int32_t blapack_sgesv(int32_t n, int32_t r, float *a, blapack_int *piv, float *b) {
#if defined(__APPLE__)
    blapack_int order = n, cols = r, lda = n, ldb = n, info = 0;
    sgesv_(&order, &cols, a, &lda, piv, b, &ldb, &info);
    return info;
#else
    return LAPACKE_sgesv_work(LAPACK_COL_MAJOR, n, r, a, n, piv, b, n);
#endif
}

int32_t blapack_dgetrf(int32_t m, int32_t n, double *a, blapack_int *piv) {
#if defined(__APPLE__)
    blapack_int rows = m, cols = n, lda = m, info = 0;
    dgetrf_(&rows, &cols, a, &lda, piv, &info);
    return info;
#else
    return LAPACKE_dgetrf_work(LAPACK_COL_MAJOR, m, n, a, m, piv);
#endif
}

int32_t blapack_dgetrs(int32_t trans, int32_t n, int32_t r, const double *a,
                        const blapack_int *piv, double *b) {
    char op = trans ? 'T' : 'N';
#if defined(__APPLE__)
    blapack_int order = n, cols = r, lda = n, ldb = n, info = 0;
    dgetrs_(&op, &order, &cols, (double *)a, &lda, (blapack_int *)piv, b, &ldb, &info);
    return info;
#else
    return LAPACKE_dgetrs_work(LAPACK_COL_MAJOR, op, n, r, a, n, piv, b, n);
#endif
}

int32_t blapack_dgesv(int32_t n, int32_t r, double *a, blapack_int *piv, double *b) {
#if defined(__APPLE__)
    blapack_int order = n, cols = r, lda = n, ldb = n, info = 0;
    dgesv_(&order, &cols, a, &lda, piv, b, &ldb, &info);
    return info;
#else
    return LAPACKE_dgesv_work(LAPACK_COL_MAJOR, n, r, a, n, piv, b, n);
#endif
}
