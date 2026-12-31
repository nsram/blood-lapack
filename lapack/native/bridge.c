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

/* Real QR. A workspace length of -1 queries the provider. Blood owns and
   validates the workspace. Column-major leading dimensions equal row counts. */
int32_t blapack_sgeqrf(int32_t m, int32_t n, float *a, float *tau, float *work, int32_t lwork) {
#if defined(__APPLE__)
    blapack_int rows = m, cols = n, ld = m, len = lwork, info = 0;
    sgeqrf_(&rows, &cols, a, &ld, tau, work, &len, &info);
    return info;
#else
    return LAPACKE_sgeqrf_work(LAPACK_COL_MAJOR, m, n, a, m, tau, work, lwork);
#endif
}

int32_t blapack_sgeqp3(int32_t m, int32_t n, float *a, blapack_int *jpvt, float *tau,
                       float *work, int32_t lwork) {
#if defined(__APPLE__)
    blapack_int rows = m, cols = n, ld = m, len = lwork, info = 0;
    sgeqp3_(&rows, &cols, a, &ld, jpvt, tau, work, &len, &info);
    return info;
#else
    return LAPACKE_sgeqp3_work(LAPACK_COL_MAJOR, m, n, a, m, jpvt, tau, work, lwork);
#endif
}

int32_t blapack_sorgqr(int32_t m, int32_t n, int32_t k, float *a, const float *tau,
                       float *work, int32_t lwork) {
#if defined(__APPLE__)
    blapack_int rows = m, cols = n, count = k, ld = m, len = lwork, info = 0;
    sorgqr_(&rows, &cols, &count, a, &ld, (float *)tau, work, &len, &info);
    return info;
#else
    return LAPACKE_sorgqr_work(LAPACK_COL_MAJOR, m, n, k, a, m, tau, work, lwork);
#endif
}

int32_t blapack_sormqr(int32_t right, int32_t trans, int32_t m, int32_t n, int32_t k,
                       const float *a, const float *tau, float *c, float *work, int32_t lwork) {
    char side = right ? 'R' : 'L', op = trans ? 'T' : 'N';
    blapack_int ld = right ? n : m;
#if defined(__APPLE__)
    blapack_int rows = m, cols = n, count = k, ldc = m, len = lwork, info = 0;
    sormqr_(&side, &op, &rows, &cols, &count, (float *)a, &ld, (float *)tau,
            c, &ldc, work, &len, &info);
    return info;
#else
    return LAPACKE_sormqr_work(LAPACK_COL_MAJOR, side, op, m, n, k, a, ld, tau, c, m, work, lwork);
#endif
}

int32_t blapack_dgeqrf(int32_t m, int32_t n, double *a, double *tau, double *work, int32_t lwork) {
#if defined(__APPLE__)
    blapack_int rows = m, cols = n, ld = m, len = lwork, info = 0;
    dgeqrf_(&rows, &cols, a, &ld, tau, work, &len, &info);
    return info;
#else
    return LAPACKE_dgeqrf_work(LAPACK_COL_MAJOR, m, n, a, m, tau, work, lwork);
#endif
}

int32_t blapack_dgeqp3(int32_t m, int32_t n, double *a, blapack_int *jpvt, double *tau,
                       double *work, int32_t lwork) {
#if defined(__APPLE__)
    blapack_int rows = m, cols = n, ld = m, len = lwork, info = 0;
    dgeqp3_(&rows, &cols, a, &ld, jpvt, tau, work, &len, &info);
    return info;
#else
    return LAPACKE_dgeqp3_work(LAPACK_COL_MAJOR, m, n, a, m, jpvt, tau, work, lwork);
#endif
}

int32_t blapack_dorgqr(int32_t m, int32_t n, int32_t k, double *a, const double *tau,
                       double *work, int32_t lwork) {
#if defined(__APPLE__)
    blapack_int rows = m, cols = n, count = k, ld = m, len = lwork, info = 0;
    dorgqr_(&rows, &cols, &count, a, &ld, (double *)tau, work, &len, &info);
    return info;
#else
    return LAPACKE_dorgqr_work(LAPACK_COL_MAJOR, m, n, k, a, m, tau, work, lwork);
#endif
}

int32_t blapack_dormqr(int32_t right, int32_t trans, int32_t m, int32_t n, int32_t k,
                       const double *a, const double *tau, double *c, double *work, int32_t lwork) {
    char side = right ? 'R' : 'L', op = trans ? 'T' : 'N';
    blapack_int ld = right ? n : m;
#if defined(__APPLE__)
    blapack_int rows = m, cols = n, count = k, ldc = m, len = lwork, info = 0;
    dormqr_(&side, &op, &rows, &cols, &count, (double *)a, &ld, (double *)tau,
            c, &ldc, work, &len, &info);
    return info;
#else
    return LAPACKE_dormqr_work(LAPACK_COL_MAJOR, side, op, m, n, k, a, ld, tau, c, m, work, lwork);
#endif
}

/* JOBZ=S writes m by k U and k by n VT. Both the query and the actual
   call use private packed buffers and a caller-owned LP64 workspace. */
int32_t blapack_sgesdd(int32_t m, int32_t n, float *a, float *s, float *u, float *vt,
                       float *work, int32_t lwork, blapack_int *iwork) {
    blapack_int k = m < n ? m : n;
#if defined(__APPLE__)
    char job = 'S';
    blapack_int rows = m, cols = n, ld = m, len = lwork, info = 0;
    sgesdd_(&job, &rows, &cols, a, &ld, s, u, &ld, vt, &k, work, &len, iwork, &info);
    return info;
#else
    return LAPACKE_sgesdd_work(LAPACK_COL_MAJOR, 'S', m, n, a, m, s, u, m, vt, k, work, lwork, iwork);
#endif
}

int32_t blapack_dgesdd(int32_t m, int32_t n, double *a, double *s, double *u, double *vt,
                       double *work, int32_t lwork, blapack_int *iwork) {
    blapack_int k = m < n ? m : n;
#if defined(__APPLE__)
    char job = 'S';
    blapack_int rows = m, cols = n, ld = m, len = lwork, info = 0;
    dgesdd_(&job, &rows, &cols, a, &ld, s, u, &ld, vt, &k, work, &len, iwork, &info);
    return info;
#else
    return LAPACKE_dgesdd_work(LAPACK_COL_MAJOR, 'S', m, n, a, m, s, u, m, vt, k, work, lwork, iwork);
#endif
}

/* Both input triangle conventions are packed into column-major lower storage.
   Query and execution use the same job and both explicit workspace lengths. */
int32_t blapack_ssyevd(int32_t vectors, int32_t n, float *a, float *w,
                       float *work, int32_t lwork, blapack_int *iwork, int32_t liwork) {
    char job = vectors ? 'V' : 'N', uplo = 'L';
#if defined(__APPLE__)
    blapack_int order = n, ld = n, len = lwork, ilen = liwork, info = 0;
    ssyevd_(&job, &uplo, &order, a, &ld, w, work, &len, iwork, &ilen, &info);
    return info;
#else
    return LAPACKE_ssyevd_work(LAPACK_COL_MAJOR, job, uplo, n, a, n, w, work, lwork, iwork, liwork);
#endif
}

int32_t blapack_dsyevd(int32_t vectors, int32_t n, double *a, double *w,
                       double *work, int32_t lwork, blapack_int *iwork, int32_t liwork) {
    char job = vectors ? 'V' : 'N', uplo = 'L';
#if defined(__APPLE__)
    blapack_int order = n, ld = n, len = lwork, ilen = liwork, info = 0;
    dsyevd_(&job, &uplo, &order, a, &ld, w, work, &len, iwork, &ilen, &info);
    return info;
#else
    return LAPACKE_dsyevd_work(LAPACK_COL_MAJOR, job, uplo, n, a, n, w, work, lwork, iwork, liwork);
#endif
}

/* One-shot least squares. B has max(m,n) rows for the in-place solution. */
int32_t blapack_sgelsd(int32_t m, int32_t n, int32_t nrhs, float *a, float *b, float *s,
                       float rcond, blapack_int *rank, float *work, int32_t lwork, blapack_int *iwork) {
    blapack_int h = m > n ? m : n;
#if defined(__APPLE__)
    blapack_int rows = m, cols = n, r = nrhs, ld = m, len = lwork, info = 0;
    sgelsd_(&rows, &cols, &r, a, &ld, b, &h, s, &rcond, rank, work, &len, iwork, &info);
    return info;
#else
    return LAPACKE_sgelsd_work(LAPACK_COL_MAJOR, m, n, nrhs, a, m, b, h, s,
                               rcond, rank, work, lwork, iwork);
#endif
}

int32_t blapack_dgelsd(int32_t m, int32_t n, int32_t nrhs, double *a, double *b, double *s,
                       double rcond, blapack_int *rank, double *work, int32_t lwork, blapack_int *iwork) {
    blapack_int h = m > n ? m : n;
#if defined(__APPLE__)
    blapack_int rows = m, cols = n, r = nrhs, ld = m, len = lwork, info = 0;
    dgelsd_(&rows, &cols, &r, a, &ld, b, &h, s, &rcond, rank, work, &len, iwork, &info);
    return info;
#else
    return LAPACKE_dgelsd_work(LAPACK_COL_MAJOR, m, n, nrhs, a, m, b, h, s,
                               rcond, rank, work, lwork, iwork);
#endif
}
