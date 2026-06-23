#include <cstdint>

namespace {

template <typename Scalar>
void gemm_naive(const std::int32_t m,
                const std::int32_t k,
                const std::int32_t n,
                const Scalar* a,
                const Scalar* b,
                Scalar* c) {
#pragma omp parallel for schedule(static)
    for (std::int32_t i = 0; i < m; ++i) {
        const std::int32_t a_row_offset = i * k;
        const std::int32_t c_row_offset = i * n;
        for (std::int32_t p = 0; p < k; ++p) {
            const Scalar a_ip = a[a_row_offset + p];
            const std::int32_t b_row_offset = p * n;
#pragma omp simd
            for (std::int32_t j = 0; j < n; ++j) {
                c[c_row_offset + j] += a_ip * b[b_row_offset + j];
            }
        }
    }
}

}  // namespace

extern "C" void gemm_cpp_naive_f32(const std::int32_t m,
                                    const std::int32_t k,
                                    const std::int32_t n,
                                    const float* a,
                                    const float* b,
                                    float* c) {
    gemm_naive(m, k, n, a, b, c);
}

extern "C" void gemm_cpp_naive_f64(const std::int32_t m,
                                    const std::int32_t k,
                                    const std::int32_t n,
                                    const double* a,
                                    const double* b,
                                    double* c) {
    gemm_naive(m, k, n, a, b, c);
}
