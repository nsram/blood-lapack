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
