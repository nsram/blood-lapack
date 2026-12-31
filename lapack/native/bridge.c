/* The input is row-major. Its transposed view is column-major with the same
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
