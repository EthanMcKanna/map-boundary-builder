#pragma once
// BLAS should use a serial implementation on Linux. Jobs parallelize at
// the image-strip level so each worker has a bounded scratch allocation.
#if defined(__APPLE__)
#if __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ >= 130300
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#else
#include <cblas.h>
#endif
#include <algorithm>

namespace boundary {
template <class F> void strips(int h, int chunks, F work) {
    int n = std::min(chunks, h);
    if (n < 2) {
        work(0, h, 0);
        return;
    }
#if defined(__APPLE__)
    struct Args {
        int n, h;
        F& task;
    } args{n, h, work};
    dispatch_apply_f(n, DISPATCH_APPLY_AUTO, &args, [](void* ptr, size_t j) {
        auto& a = *static_cast<Args*>(ptr);
        int i = int(j);
        a.task(i * a.h / a.n, (i + 1) * a.h / a.n, i);
    });
#else
#pragma omp parallel for num_threads(n) schedule(static)
    for (int i = 0; i < n; ++i)
        work(i * h / n, (i + 1) * h / n, i);
#endif
}

inline void multiply(const float* a, const float* b, float* dst, int m, int n, int k) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.f, a, k, b, n, 0.f, dst, n);
}

} // namespace boundary
