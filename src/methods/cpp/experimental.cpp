#include <algorithm>
#include <cstdint>
#include <vector>

#if defined(__GNUC__) || defined(__clang__) || defined(__INTEL_LLVM_COMPILER)
#define GEMM_NOINLINE __attribute__((noinline))
#else
#define GEMM_NOINLINE
#endif

namespace {

void pack_b_f32(const std::int32_t n,
                const std::int32_t kk,
                const std::int32_t jj,
                const std::int32_t k_len,
                const std::int32_t n_len,
                const float* b,
                float* b_pack) {
    for (std::int32_t p_rel = 0; p_rel < k_len; ++p_rel) {
        const std::int32_t src_base = (kk + p_rel) * n + jj;
        const std::int32_t dst_base = p_rel * n_len;
#pragma omp simd
        for (std::int32_t j_rel = 0; j_rel < n_len; ++j_rel) {
            b_pack[dst_base + j_rel] = b[src_base + j_rel];
        }
    }
}

void pack_b_f64(const std::int32_t n,
                const std::int32_t kk,
                const std::int32_t jj,
                const std::int32_t k_len,
                const std::int32_t n_len,
                const double* b,
                double* b_pack) {
    for (std::int32_t p_rel = 0; p_rel < k_len; ++p_rel) {
        const std::int32_t src_base = (kk + p_rel) * n + jj;
        const std::int32_t dst_base = p_rel * n_len;
#pragma omp simd
        for (std::int32_t j_rel = 0; j_rel < n_len; ++j_rel) {
            b_pack[dst_base + j_rel] = b[src_base + j_rel];
        }
    }
}

void pack_a_f32(const std::int32_t k,
                const std::int32_t ii,
                const std::int32_t kk,
                const std::int32_t i_len,
                const std::int32_t k_len,
                const float* a,
                float* a_pack) {
    for (std::int32_t i_rel = 0; i_rel < i_len; ++i_rel) {
        const std::int32_t src_base = (ii + i_rel) * k + kk;
        const std::int32_t dst_base = i_rel * k_len;
#pragma omp simd
        for (std::int32_t p_rel = 0; p_rel < k_len; ++p_rel) {
            a_pack[dst_base + p_rel] = a[src_base + p_rel];
        }
    }
}

void pack_a_f64(const std::int32_t k,
                const std::int32_t ii,
                const std::int32_t kk,
                const std::int32_t i_len,
                const std::int32_t k_len,
                const double* a,
                double* a_pack) {
    for (std::int32_t i_rel = 0; i_rel < i_len; ++i_rel) {
        const std::int32_t src_base = (ii + i_rel) * k + kk;
        const std::int32_t panel_base = (i_rel / 4) * 4 * k_len;
        const std::int32_t lane = i_rel % 4;
#pragma omp simd
        for (std::int32_t p_rel = 0; p_rel < k_len; ++p_rel) {
            a_pack[panel_base + p_rel * 4 + lane] = a[src_base + p_rel];
        }
    }
}

void pack_a_f64_6(const std::int32_t k,
                  const std::int32_t ii,
                  const std::int32_t kk,
                  const std::int32_t i_len,
                  const std::int32_t k_len,
                  const double* a,
                  double* a_pack) {
    for (std::int32_t i_rel = 0; i_rel < i_len; ++i_rel) {
        const std::int32_t src_base = (ii + i_rel) * k + kk;
        const std::int32_t panel_base = (i_rel / 6) * 6 * k_len;
        const std::int32_t lane = i_rel % 6;
#pragma omp simd
        for (std::int32_t p_rel = 0; p_rel < k_len; ++p_rel) {
            a_pack[panel_base + p_rel * 6 + lane] = a[src_base + p_rel];
        }
    }
}

void micro_f32_8x8(const std::int32_t k_len,
                   const std::int32_t n,
                   const std::int32_t n_len,
                   const std::int32_t ii,
                   const std::int32_t jj,
                   const std::int32_t i_rel,
                   const std::int32_t j_rel,
                   const float* a_pack,
                   const float* b_pack,
                   float* c) {
    float acc[8][8];
    for (std::int32_t row = 0; row < 8; ++row) {
        const std::int32_t c_base = (ii + i_rel + row) * n + jj + j_rel;
#pragma omp simd
        for (std::int32_t col = 0; col < 8; ++col) {
            acc[row][col] = c[c_base + col];
        }
    }

    for (std::int32_t p_rel = 0; p_rel < k_len; ++p_rel) {
        const std::int32_t b_base = p_rel * n_len + j_rel;
        for (std::int32_t row = 0; row < 8; ++row) {
            const float a_value = a_pack[(i_rel + row) * k_len + p_rel];
#pragma omp simd
            for (std::int32_t col = 0; col < 8; ++col) {
                acc[row][col] += a_value * b_pack[b_base + col];
            }
        }
    }

    for (std::int32_t row = 0; row < 8; ++row) {
        const std::int32_t c_base = (ii + i_rel + row) * n + jj + j_rel;
#pragma omp simd
        for (std::int32_t col = 0; col < 8; ++col) {
            c[c_base + col] = acc[row][col];
        }
    }
}

void micro_f64_4x8(const std::int32_t k_len,
                   const std::int32_t n,
                   const std::int32_t n_len,
                   const std::int32_t ii,
                   const std::int32_t jj,
                   const std::int32_t i_rel,
                   const std::int32_t j_rel,
                   const double* a_pack,
                   const double* b_pack,
                   double* c) {
    double acc[4][8];
    for (std::int32_t row = 0; row < 4; ++row) {
        const std::int32_t c_base = (ii + i_rel + row) * n + jj + j_rel;
#pragma omp simd
        for (std::int32_t col = 0; col < 8; ++col) {
            acc[row][col] = c[c_base + col];
        }
    }

    const std::int32_t panel_base = (i_rel / 4) * 4 * k_len;
    for (std::int32_t p_rel = 0; p_rel < k_len; ++p_rel) {
        const std::int32_t a_base = panel_base + p_rel * 4;
        const std::int32_t b_base = p_rel * n_len + j_rel;
        for (std::int32_t row = 0; row < 4; ++row) {
            const double a_value = a_pack[a_base + row];
#pragma omp simd
            for (std::int32_t col = 0; col < 8; ++col) {
                acc[row][col] += a_value * b_pack[b_base + col];
            }
        }
    }

    for (std::int32_t row = 0; row < 4; ++row) {
        const std::int32_t c_base = (ii + i_rel + row) * n + jj + j_rel;
#pragma omp simd
        for (std::int32_t col = 0; col < 8; ++col) {
            c[c_base + col] = acc[row][col];
        }
    }
}

void micro_f64_6x8_gemm(const std::int32_t k_len,
                        const std::int32_t n,
                        const std::int32_t n_len,
                        const std::int32_t ii,
                        const std::int32_t jj,
                        const std::int32_t i_rel,
                        const std::int32_t j_rel,
                        const double* a_pack,
                        const double* b_pack,
                        double* c) {
    double acc[6][8];
    for (std::int32_t row = 0; row < 6; ++row) {
        const std::int32_t c_base = (ii + i_rel + row) * n + jj + j_rel;
#pragma omp simd
        for (std::int32_t col = 0; col < 8; ++col) {
            acc[row][col] = c[c_base + col];
        }
    }

    const std::int32_t panel_base = (i_rel / 6) * 6 * k_len;
    for (std::int32_t p_rel = 0; p_rel < k_len; ++p_rel) {
        const std::int32_t a_base = panel_base + p_rel * 6;
        const std::int32_t b_base = p_rel * n_len + j_rel;
        for (std::int32_t row = 0; row < 6; ++row) {
            const double a_value = a_pack[a_base + row];
#pragma omp simd
            for (std::int32_t col = 0; col < 8; ++col) {
                acc[row][col] += a_value * b_pack[b_base + col];
            }
        }
    }

    for (std::int32_t row = 0; row < 6; ++row) {
        const std::int32_t c_base = (ii + i_rel + row) * n + jj + j_rel;
#pragma omp simd
        for (std::int32_t col = 0; col < 8; ++col) {
            c[c_base + col] = acc[row][col];
        }
    }
}

void micro_f64_6x8_gemm_beta0(const std::int32_t k_len,
                              const std::int32_t n,
                              const std::int32_t n_len,
                              const std::int32_t ii,
                              const std::int32_t jj,
                              const std::int32_t i_rel,
                              const std::int32_t j_rel,
                              const double* a_pack,
                              const double* b_pack,
                              double* c) {
    double acc[6][8];
    for (std::int32_t row = 0; row < 6; ++row) {
#pragma omp simd
        for (std::int32_t col = 0; col < 8; ++col) {
            acc[row][col] = 0.0;
        }
    }

    const std::int32_t panel_base = (i_rel / 6) * 6 * k_len;
    for (std::int32_t p_rel = 0; p_rel < k_len; ++p_rel) {
        const std::int32_t a_base = panel_base + p_rel * 6;
        const std::int32_t b_base = p_rel * n_len + j_rel;
        for (std::int32_t row = 0; row < 6; ++row) {
            const double a_value = a_pack[a_base + row];
#pragma omp simd
            for (std::int32_t col = 0; col < 8; ++col) {
                acc[row][col] += a_value * b_pack[b_base + col];
            }
        }
    }

    for (std::int32_t row = 0; row < 6; ++row) {
        const std::int32_t c_base = (ii + i_rel + row) * n + jj + j_rel;
#pragma omp simd
        for (std::int32_t col = 0; col < 8; ++col) {
            c[c_base + col] = acc[row][col];
        }
    }
}

void micro_f64_6x8_packc_beta0(const std::int32_t k_len,
                               const std::int32_t c_ld,
                               const std::int32_t i_rel,
                               const std::int32_t j_rel,
                               const double* a_pack,
                               const double* b_pack,
                               double* c_panel) {
    double acc[6][8];
    for (std::int32_t row = 0; row < 6; ++row) {
#pragma omp simd
        for (std::int32_t col = 0; col < 8; ++col) {
            acc[row][col] = 0.0;
        }
    }

    const std::int32_t panel_base = (i_rel / 6) * 6 * k_len;
    for (std::int32_t p_rel = 0; p_rel < k_len; ++p_rel) {
        const std::int32_t a_base = panel_base + p_rel * 6;
        const std::int32_t b_base = p_rel * c_ld + j_rel;
        for (std::int32_t row = 0; row < 6; ++row) {
            const double a_value = a_pack[a_base + row];
#pragma omp simd
            for (std::int32_t col = 0; col < 8; ++col) {
                acc[row][col] += a_value * b_pack[b_base + col];
            }
        }
    }

    for (std::int32_t row = 0; row < 6; ++row) {
        const std::int32_t c_base = (i_rel + row) * c_ld + j_rel;
#pragma omp simd
        for (std::int32_t col = 0; col < 8; ++col) {
            c_panel[c_base + col] = acc[row][col];
        }
    }
}

void micro_f64_6x8_packc_accum(const std::int32_t k_len,
                               const std::int32_t c_ld,
                               const std::int32_t i_rel,
                               const std::int32_t j_rel,
                               const double* a_pack,
                               const double* b_pack,
                               double* c_panel) {
    double acc[6][8];
    for (std::int32_t row = 0; row < 6; ++row) {
        const std::int32_t c_base = (i_rel + row) * c_ld + j_rel;
#pragma omp simd
        for (std::int32_t col = 0; col < 8; ++col) {
            acc[row][col] = c_panel[c_base + col];
        }
    }

    const std::int32_t panel_base = (i_rel / 6) * 6 * k_len;
    for (std::int32_t p_rel = 0; p_rel < k_len; ++p_rel) {
        const std::int32_t a_base = panel_base + p_rel * 6;
        const std::int32_t b_base = p_rel * c_ld + j_rel;
        for (std::int32_t row = 0; row < 6; ++row) {
            const double a_value = a_pack[a_base + row];
#pragma omp simd
            for (std::int32_t col = 0; col < 8; ++col) {
                acc[row][col] += a_value * b_pack[b_base + col];
            }
        }
    }

    for (std::int32_t row = 0; row < 6; ++row) {
        const std::int32_t c_base = (i_rel + row) * c_ld + j_rel;
#pragma omp simd
        for (std::int32_t col = 0; col < 8; ++col) {
            c_panel[c_base + col] = acc[row][col];
        }
    }
}

void scalar_tile_f32(const std::int32_t k_len,
                     const std::int32_t n,
                     const std::int32_t n_len,
                     const std::int32_t ii,
                     const std::int32_t jj,
                     const std::int32_t i_rel,
                     const std::int32_t j_rel,
                     const std::int32_t i_tile,
                     const std::int32_t j_tile,
                     const float* a_pack,
                     const float* b_pack,
                     float* c) {
    for (std::int32_t i_inner = 0; i_inner < i_tile; ++i_inner) {
        for (std::int32_t j_inner = 0; j_inner < j_tile; ++j_inner) {
            const std::int32_t c_index =
                (ii + i_rel + i_inner) * n + jj + j_rel + j_inner;
            float sum_value = c[c_index];
            for (std::int32_t p_rel = 0; p_rel < k_len; ++p_rel) {
                sum_value +=
                    a_pack[(i_rel + i_inner) * k_len + p_rel] *
                    b_pack[p_rel * n_len + j_rel + j_inner];
            }
            c[c_index] = sum_value;
        }
    }
}

void scalar_tile_f64(const std::int32_t k_len,
                     const std::int32_t n,
                     const std::int32_t n_len,
                     const std::int32_t ii,
                     const std::int32_t jj,
                     const std::int32_t i_rel,
                     const std::int32_t j_rel,
                     const std::int32_t i_tile,
                     const std::int32_t j_tile,
                     const double* a_pack,
                     const double* b_pack,
                     double* c) {
    for (std::int32_t i_inner = 0; i_inner < i_tile; ++i_inner) {
        const std::int32_t row_rel = i_rel + i_inner;
        for (std::int32_t j_inner = 0; j_inner < j_tile; ++j_inner) {
            const std::int32_t c_index =
                (ii + row_rel) * n + jj + j_rel + j_inner;
            double sum_value = c[c_index];
            for (std::int32_t p_rel = 0; p_rel < k_len; ++p_rel) {
                const std::int32_t a_index =
                    (row_rel / 4) * 4 * k_len + p_rel * 4 + row_rel % 4;
                sum_value +=
                    a_pack[a_index] * b_pack[p_rel * n_len + j_rel + j_inner];
            }
            c[c_index] = sum_value;
        }
    }
}

void scalar_tile_f64_6(const std::int32_t k_len,
                       const std::int32_t n,
                       const std::int32_t n_len,
                       const std::int32_t ii,
                       const std::int32_t jj,
                       const std::int32_t i_rel,
                       const std::int32_t j_rel,
                       const std::int32_t i_tile,
                       const std::int32_t j_tile,
                       const double* a_pack,
                       const double* b_pack,
                       double* c) {
    for (std::int32_t i_inner = 0; i_inner < i_tile; ++i_inner) {
        const std::int32_t row_rel = i_rel + i_inner;
        for (std::int32_t j_inner = 0; j_inner < j_tile; ++j_inner) {
            const std::int32_t c_index =
                (ii + row_rel) * n + jj + j_rel + j_inner;
            double sum_value = c[c_index];
            for (std::int32_t p_rel = 0; p_rel < k_len; ++p_rel) {
                const std::int32_t a_index =
                    (row_rel / 6) * 6 * k_len + p_rel * 6 + row_rel % 6;
                sum_value +=
                    a_pack[a_index] * b_pack[p_rel * n_len + j_rel + j_inner];
            }
            c[c_index] = sum_value;
        }
    }
}

void scalar_tile_f64_6_beta0(const std::int32_t k_len,
                             const std::int32_t n,
                             const std::int32_t n_len,
                             const std::int32_t ii,
                             const std::int32_t jj,
                             const std::int32_t i_rel,
                             const std::int32_t j_rel,
                             const std::int32_t i_tile,
                             const std::int32_t j_tile,
                             const double* a_pack,
                             const double* b_pack,
                             double* c) {
    for (std::int32_t i_inner = 0; i_inner < i_tile; ++i_inner) {
        const std::int32_t row_rel = i_rel + i_inner;
        for (std::int32_t j_inner = 0; j_inner < j_tile; ++j_inner) {
            const std::int32_t c_index =
                (ii + row_rel) * n + jj + j_rel + j_inner;
            double sum_value = 0.0;
            for (std::int32_t p_rel = 0; p_rel < k_len; ++p_rel) {
                const std::int32_t a_index =
                    (row_rel / 6) * 6 * k_len + p_rel * 6 + row_rel % 6;
                sum_value +=
                    a_pack[a_index] * b_pack[p_rel * n_len + j_rel + j_inner];
            }
            c[c_index] = sum_value;
        }
    }
}

void scalar_tile_f64_6_packc_beta0(const std::int32_t k_len,
                                   const std::int32_t c_ld,
                                   const std::int32_t i_rel,
                                   const std::int32_t j_rel,
                                   const std::int32_t i_tile,
                                   const std::int32_t j_tile,
                                   const double* a_pack,
                                   const double* b_pack,
                                   double* c_panel) {
    for (std::int32_t i_inner = 0; i_inner < i_tile; ++i_inner) {
        const std::int32_t row_rel = i_rel + i_inner;
        for (std::int32_t j_inner = 0; j_inner < j_tile; ++j_inner) {
            double sum_value = 0.0;
            for (std::int32_t p_rel = 0; p_rel < k_len; ++p_rel) {
                const std::int32_t a_index =
                    (row_rel / 6) * 6 * k_len + p_rel * 6 + row_rel % 6;
                sum_value +=
                    a_pack[a_index] * b_pack[p_rel * c_ld + j_rel + j_inner];
            }
            c_panel[row_rel * c_ld + j_rel + j_inner] = sum_value;
        }
    }
}

void scalar_tile_f64_6_packc_accum(const std::int32_t k_len,
                                   const std::int32_t c_ld,
                                   const std::int32_t i_rel,
                                   const std::int32_t j_rel,
                                   const std::int32_t i_tile,
                                   const std::int32_t j_tile,
                                   const double* a_pack,
                                   const double* b_pack,
                                   double* c_panel) {
    for (std::int32_t i_inner = 0; i_inner < i_tile; ++i_inner) {
        const std::int32_t row_rel = i_rel + i_inner;
        for (std::int32_t j_inner = 0; j_inner < j_tile; ++j_inner) {
            const std::int32_t c_index = row_rel * c_ld + j_rel + j_inner;
            double sum_value = c_panel[c_index];
            for (std::int32_t p_rel = 0; p_rel < k_len; ++p_rel) {
                const std::int32_t a_index =
                    (row_rel / 6) * 6 * k_len + p_rel * 6 + row_rel % 6;
                sum_value +=
                    a_pack[a_index] * b_pack[p_rel * c_ld + j_rel + j_inner];
            }
            c_panel[c_index] = sum_value;
        }
    }
}

void store_c_panel_f64(const std::int32_t n,
                       const std::int32_t ii,
                       const std::int32_t jj,
                       const std::int32_t i_len,
                       const std::int32_t n_len,
                       const double* c_panel,
                       double* c) {
    for (std::int32_t i_rel = 0; i_rel < i_len; ++i_rel) {
        const std::int32_t src_base = i_rel * n_len;
        const std::int32_t dst_base = (ii + i_rel) * n + jj;
#pragma omp simd
        for (std::int32_t j_rel = 0; j_rel < n_len; ++j_rel) {
            c[dst_base + j_rel] = c_panel[src_base + j_rel];
        }
    }
}

void run_f32_8x8(const std::int32_t m,
                 const std::int32_t k,
                 const std::int32_t n,
                 const float* a,
                 const float* b,
                 float* c,
                 const std::int32_t mc,
                 const std::int32_t kc,
                 const std::int32_t nc,
                 const bool dynamic_schedule) {
    const std::int32_t j_panel_count = (n + nc - 1) / nc;
    std::vector<std::int32_t> b_offsets(j_panel_count);
    std::vector<std::int32_t> b_j_starts(j_panel_count);
    std::vector<std::int32_t> b_n_lens(j_panel_count);

    for (std::int32_t kk = 0; kk < k; kk += kc) {
        const std::int32_t k_len = std::min(kc, k - kk);
        std::vector<float> b_slab(k_len * n);

        std::int32_t next_b_offset = 0;
        for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
            const std::int32_t jj = j_panel * nc;
            const std::int32_t n_len = std::min(nc, n - jj);
            b_offsets[j_panel] = next_b_offset;
            b_j_starts[j_panel] = jj;
            b_n_lens[j_panel] = n_len;
            next_b_offset += k_len * n_len;
        }

#pragma omp parallel
        {
            if (dynamic_schedule) {
#pragma omp for schedule(dynamic)
                for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
                    pack_b_f32(
                        n,
                        kk,
                        b_j_starts[j_panel],
                        k_len,
                        b_n_lens[j_panel],
                        b,
                        b_slab.data() + b_offsets[j_panel]);
                }
            } else {
#pragma omp for schedule(static)
                for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
                    pack_b_f32(
                        n,
                        kk,
                        b_j_starts[j_panel],
                        k_len,
                        b_n_lens[j_panel],
                        b,
                        b_slab.data() + b_offsets[j_panel]);
                }
            }

            std::vector<float> a_pack(mc * kc);
            if (dynamic_schedule) {
#pragma omp for schedule(dynamic)
                for (std::int32_t ii = 0; ii < m; ii += mc) {
                    const std::int32_t i_len = std::min(mc, m - ii);
                    pack_a_f32(k, ii, kk, i_len, k_len, a, a_pack.data());
                    for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
                        const std::int32_t jj = b_j_starts[j_panel];
                        const std::int32_t n_len = b_n_lens[j_panel];
                        const float* b_pack = b_slab.data() + b_offsets[j_panel];
                        for (std::int32_t i_rel = 0; i_rel < i_len; i_rel += 8) {
                            const std::int32_t i_tile = std::min(8, i_len - i_rel);
                            for (std::int32_t j_rel = 0; j_rel < n_len; j_rel += 8) {
                                const std::int32_t j_tile =
                                    std::min(8, n_len - j_rel);
                                if (i_tile == 8 && j_tile == 8) {
                                    micro_f32_8x8(
                                        k_len,
                                        n,
                                        n_len,
                                        ii,
                                        jj,
                                        i_rel,
                                        j_rel,
                                        a_pack.data(),
                                        b_pack,
                                        c);
                                } else {
                                    scalar_tile_f32(
                                        k_len,
                                        n,
                                        n_len,
                                        ii,
                                        jj,
                                        i_rel,
                                        j_rel,
                                        i_tile,
                                        j_tile,
                                        a_pack.data(),
                                        b_pack,
                                        c);
                                }
                            }
                        }
                    }
                }
            } else {
#pragma omp for schedule(static)
                for (std::int32_t ii = 0; ii < m; ii += mc) {
                    const std::int32_t i_len = std::min(mc, m - ii);
                    pack_a_f32(k, ii, kk, i_len, k_len, a, a_pack.data());
                    for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
                        const std::int32_t jj = b_j_starts[j_panel];
                        const std::int32_t n_len = b_n_lens[j_panel];
                        const float* b_pack = b_slab.data() + b_offsets[j_panel];
                        for (std::int32_t i_rel = 0; i_rel < i_len; i_rel += 8) {
                            const std::int32_t i_tile = std::min(8, i_len - i_rel);
                            for (std::int32_t j_rel = 0; j_rel < n_len; j_rel += 8) {
                                const std::int32_t j_tile =
                                    std::min(8, n_len - j_rel);
                                if (i_tile == 8 && j_tile == 8) {
                                    micro_f32_8x8(
                                        k_len,
                                        n,
                                        n_len,
                                        ii,
                                        jj,
                                        i_rel,
                                        j_rel,
                                        a_pack.data(),
                                        b_pack,
                                        c);
                                } else {
                                    scalar_tile_f32(
                                        k_len,
                                        n,
                                        n_len,
                                        ii,
                                        jj,
                                        i_rel,
                                        j_rel,
                                        i_tile,
                                        j_tile,
                                        a_pack.data(),
                                        b_pack,
                                        c);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void run_f64_4x8(const std::int32_t m,
                 const std::int32_t k,
                 const std::int32_t n,
                 const double* a,
                 const double* b,
                 double* c,
                 const std::int32_t mc,
                 const std::int32_t kc,
                 const std::int32_t nc,
                 const bool dynamic_schedule) {
    const std::int32_t j_panel_count = (n + nc - 1) / nc;
    std::vector<std::int32_t> b_offsets(j_panel_count);
    std::vector<std::int32_t> b_j_starts(j_panel_count);
    std::vector<std::int32_t> b_n_lens(j_panel_count);

    for (std::int32_t kk = 0; kk < k; kk += kc) {
        const std::int32_t k_len = std::min(kc, k - kk);
        std::vector<double> b_slab(k_len * n);

        std::int32_t next_b_offset = 0;
        for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
            const std::int32_t jj = j_panel * nc;
            const std::int32_t n_len = std::min(nc, n - jj);
            b_offsets[j_panel] = next_b_offset;
            b_j_starts[j_panel] = jj;
            b_n_lens[j_panel] = n_len;
            next_b_offset += k_len * n_len;
        }

#pragma omp parallel
        {
            if (dynamic_schedule) {
#pragma omp for schedule(dynamic)
                for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
                    pack_b_f64(
                        n,
                        kk,
                        b_j_starts[j_panel],
                        k_len,
                        b_n_lens[j_panel],
                        b,
                        b_slab.data() + b_offsets[j_panel]);
                }
            } else {
#pragma omp for schedule(static)
                for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
                    pack_b_f64(
                        n,
                        kk,
                        b_j_starts[j_panel],
                        k_len,
                        b_n_lens[j_panel],
                        b,
                        b_slab.data() + b_offsets[j_panel]);
                }
            }

            std::vector<double> a_pack(mc * kc);
            if (dynamic_schedule) {
#pragma omp for schedule(dynamic)
                for (std::int32_t ii = 0; ii < m; ii += mc) {
                    const std::int32_t i_len = std::min(mc, m - ii);
                    pack_a_f64(k, ii, kk, i_len, k_len, a, a_pack.data());
                    for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
                        const std::int32_t jj = b_j_starts[j_panel];
                        const std::int32_t n_len = b_n_lens[j_panel];
                        const double* b_pack = b_slab.data() + b_offsets[j_panel];
                        for (std::int32_t i_rel = 0; i_rel < i_len; i_rel += 4) {
                            const std::int32_t i_tile = std::min(4, i_len - i_rel);
                            for (std::int32_t j_rel = 0; j_rel < n_len; j_rel += 8) {
                                const std::int32_t j_tile =
                                    std::min(8, n_len - j_rel);
                                if (i_tile == 4 && j_tile == 8) {
                                    micro_f64_4x8(
                                        k_len,
                                        n,
                                        n_len,
                                        ii,
                                        jj,
                                        i_rel,
                                        j_rel,
                                        a_pack.data(),
                                        b_pack,
                                        c);
                                } else {
                                    scalar_tile_f64(
                                        k_len,
                                        n,
                                        n_len,
                                        ii,
                                        jj,
                                        i_rel,
                                        j_rel,
                                        i_tile,
                                        j_tile,
                                        a_pack.data(),
                                        b_pack,
                                        c);
                                }
                            }
                        }
                    }
                }
            } else {
#pragma omp for schedule(static)
                for (std::int32_t ii = 0; ii < m; ii += mc) {
                    const std::int32_t i_len = std::min(mc, m - ii);
                    pack_a_f64(k, ii, kk, i_len, k_len, a, a_pack.data());
                    for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
                        const std::int32_t jj = b_j_starts[j_panel];
                        const std::int32_t n_len = b_n_lens[j_panel];
                        const double* b_pack = b_slab.data() + b_offsets[j_panel];
                        for (std::int32_t i_rel = 0; i_rel < i_len; i_rel += 4) {
                            const std::int32_t i_tile = std::min(4, i_len - i_rel);
                            for (std::int32_t j_rel = 0; j_rel < n_len; j_rel += 8) {
                                const std::int32_t j_tile =
                                    std::min(8, n_len - j_rel);
                                if (i_tile == 4 && j_tile == 8) {
                                    micro_f64_4x8(
                                        k_len,
                                        n,
                                        n_len,
                                        ii,
                                        jj,
                                        i_rel,
                                        j_rel,
                                        a_pack.data(),
                                        b_pack,
                                        c);
                                } else {
                                    scalar_tile_f64(
                                        k_len,
                                        n,
                                        n_len,
                                        ii,
                                        jj,
                                        i_rel,
                                        j_rel,
                                        i_tile,
                                        j_tile,
                                        a_pack.data(),
                                        b_pack,
                                        c);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void run_f64_6x8(const std::int32_t m,
                 const std::int32_t k,
                 const std::int32_t n,
                 const double* a,
                 const double* b,
                 double* c,
                 const std::int32_t mc,
                 const std::int32_t kc,
                 const std::int32_t nc,
                 const bool dynamic_schedule) {
    const std::int32_t j_panel_count = (n + nc - 1) / nc;
    const std::int32_t a_pack_rows = ((mc + 5) / 6) * 6;
    std::vector<std::int32_t> b_offsets(j_panel_count);
    std::vector<std::int32_t> b_j_starts(j_panel_count);
    std::vector<std::int32_t> b_n_lens(j_panel_count);

    for (std::int32_t kk = 0; kk < k; kk += kc) {
        const std::int32_t k_len = std::min(kc, k - kk);
        std::vector<double> b_slab(k_len * n);

        std::int32_t next_b_offset = 0;
        for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
            const std::int32_t jj = j_panel * nc;
            const std::int32_t n_len = std::min(nc, n - jj);
            b_offsets[j_panel] = next_b_offset;
            b_j_starts[j_panel] = jj;
            b_n_lens[j_panel] = n_len;
            next_b_offset += k_len * n_len;
        }

#pragma omp parallel
        {
            if (dynamic_schedule) {
#pragma omp for schedule(dynamic)
                for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
                    pack_b_f64(
                        n,
                        kk,
                        b_j_starts[j_panel],
                        k_len,
                        b_n_lens[j_panel],
                        b,
                        b_slab.data() + b_offsets[j_panel]);
                }
            } else {
#pragma omp for schedule(static)
                for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
                    pack_b_f64(
                        n,
                        kk,
                        b_j_starts[j_panel],
                        k_len,
                        b_n_lens[j_panel],
                        b,
                        b_slab.data() + b_offsets[j_panel]);
                }
            }

            std::vector<double> a_pack(a_pack_rows * kc);
            if (dynamic_schedule) {
#pragma omp for schedule(dynamic)
                for (std::int32_t ii = 0; ii < m; ii += mc) {
                    const std::int32_t i_len = std::min(mc, m - ii);
                    pack_a_f64_6(k, ii, kk, i_len, k_len, a, a_pack.data());
                    for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
                        const std::int32_t jj = b_j_starts[j_panel];
                        const std::int32_t n_len = b_n_lens[j_panel];
                        const double* b_pack = b_slab.data() + b_offsets[j_panel];
                        for (std::int32_t i_rel = 0; i_rel < i_len; i_rel += 6) {
                            const std::int32_t i_tile = std::min(6, i_len - i_rel);
                            for (std::int32_t j_rel = 0; j_rel < n_len; j_rel += 8) {
                                const std::int32_t j_tile =
                                    std::min(8, n_len - j_rel);
                                if (i_tile == 6 && j_tile == 8) {
                                    micro_f64_6x8_gemm(
                                        k_len,
                                        n,
                                        n_len,
                                        ii,
                                        jj,
                                        i_rel,
                                        j_rel,
                                        a_pack.data(),
                                        b_pack,
                                        c);
                                } else {
                                    scalar_tile_f64_6(
                                        k_len,
                                        n,
                                        n_len,
                                        ii,
                                        jj,
                                        i_rel,
                                        j_rel,
                                        i_tile,
                                        j_tile,
                                        a_pack.data(),
                                        b_pack,
                                        c);
                                }
                            }
                        }
                    }
                }
            } else {
#pragma omp for schedule(static)
                for (std::int32_t ii = 0; ii < m; ii += mc) {
                    const std::int32_t i_len = std::min(mc, m - ii);
                    pack_a_f64_6(k, ii, kk, i_len, k_len, a, a_pack.data());
                    for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
                        const std::int32_t jj = b_j_starts[j_panel];
                        const std::int32_t n_len = b_n_lens[j_panel];
                        const double* b_pack = b_slab.data() + b_offsets[j_panel];
                        for (std::int32_t i_rel = 0; i_rel < i_len; i_rel += 6) {
                            const std::int32_t i_tile = std::min(6, i_len - i_rel);
                            for (std::int32_t j_rel = 0; j_rel < n_len; j_rel += 8) {
                                const std::int32_t j_tile =
                                    std::min(8, n_len - j_rel);
                                if (i_tile == 6 && j_tile == 8) {
                                    micro_f64_6x8_gemm(
                                        k_len,
                                        n,
                                        n_len,
                                        ii,
                                        jj,
                                        i_rel,
                                        j_rel,
                                        a_pack.data(),
                                        b_pack,
                                        c);
                                } else {
                                    scalar_tile_f64_6(
                                        k_len,
                                        n,
                                        n_len,
                                        ii,
                                        jj,
                                        i_rel,
                                        j_rel,
                                        i_tile,
                                        j_tile,
                                        a_pack.data(),
                                        b_pack,
                                        c);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void run_f64_6x8_beta0_first_k(const std::int32_t m,
                               const std::int32_t k,
                               const std::int32_t n,
                               const double* a,
                               const double* b,
                               double* c,
                               const std::int32_t mc,
                               const std::int32_t kc,
                               const std::int32_t nc,
                               const bool dynamic_schedule) {
    const std::int32_t j_panel_count = (n + nc - 1) / nc;
    const std::int32_t a_pack_rows = ((mc + 5) / 6) * 6;
    std::vector<std::int32_t> b_offsets(j_panel_count);
    std::vector<std::int32_t> b_j_starts(j_panel_count);
    std::vector<std::int32_t> b_n_lens(j_panel_count);

    for (std::int32_t kk = 0; kk < k; kk += kc) {
        const std::int32_t k_len = std::min(kc, k - kk);
        const bool beta0_block = kk == 0;
        std::vector<double> b_slab(k_len * n);

        std::int32_t next_b_offset = 0;
        for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
            const std::int32_t jj = j_panel * nc;
            const std::int32_t n_len = std::min(nc, n - jj);
            b_offsets[j_panel] = next_b_offset;
            b_j_starts[j_panel] = jj;
            b_n_lens[j_panel] = n_len;
            next_b_offset += k_len * n_len;
        }

#pragma omp parallel
        {
            if (dynamic_schedule) {
#pragma omp for schedule(dynamic)
                for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
                    pack_b_f64(
                        n,
                        kk,
                        b_j_starts[j_panel],
                        k_len,
                        b_n_lens[j_panel],
                        b,
                        b_slab.data() + b_offsets[j_panel]);
                }
            } else {
#pragma omp for schedule(static)
                for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
                    pack_b_f64(
                        n,
                        kk,
                        b_j_starts[j_panel],
                        k_len,
                        b_n_lens[j_panel],
                        b,
                        b_slab.data() + b_offsets[j_panel]);
                }
            }

            std::vector<double> a_pack(a_pack_rows * kc);
            if (dynamic_schedule) {
#pragma omp for schedule(dynamic)
                for (std::int32_t ii = 0; ii < m; ii += mc) {
                    const std::int32_t i_len = std::min(mc, m - ii);
                    pack_a_f64_6(k, ii, kk, i_len, k_len, a, a_pack.data());
                    for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
                        const std::int32_t jj = b_j_starts[j_panel];
                        const std::int32_t n_len = b_n_lens[j_panel];
                        const double* b_pack = b_slab.data() + b_offsets[j_panel];
                        for (std::int32_t i_rel = 0; i_rel < i_len; i_rel += 6) {
                            const std::int32_t i_tile = std::min(6, i_len - i_rel);
                            for (std::int32_t j_rel = 0; j_rel < n_len; j_rel += 8) {
                                const std::int32_t j_tile =
                                    std::min(8, n_len - j_rel);
                                if (i_tile == 6 && j_tile == 8) {
                                    if (beta0_block) {
                                        micro_f64_6x8_gemm_beta0(
                                            k_len,
                                            n,
                                            n_len,
                                            ii,
                                            jj,
                                            i_rel,
                                            j_rel,
                                            a_pack.data(),
                                            b_pack,
                                            c);
                                    } else {
                                        micro_f64_6x8_gemm(
                                            k_len,
                                            n,
                                            n_len,
                                            ii,
                                            jj,
                                            i_rel,
                                            j_rel,
                                            a_pack.data(),
                                            b_pack,
                                            c);
                                    }
                                } else {
                                    if (beta0_block) {
                                        scalar_tile_f64_6_beta0(
                                            k_len,
                                            n,
                                            n_len,
                                            ii,
                                            jj,
                                            i_rel,
                                            j_rel,
                                            i_tile,
                                            j_tile,
                                            a_pack.data(),
                                            b_pack,
                                            c);
                                    } else {
                                        scalar_tile_f64_6(
                                            k_len,
                                            n,
                                            n_len,
                                            ii,
                                            jj,
                                            i_rel,
                                            j_rel,
                                            i_tile,
                                            j_tile,
                                            a_pack.data(),
                                            b_pack,
                                            c);
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
#pragma omp for schedule(static)
                for (std::int32_t ii = 0; ii < m; ii += mc) {
                    const std::int32_t i_len = std::min(mc, m - ii);
                    pack_a_f64_6(k, ii, kk, i_len, k_len, a, a_pack.data());
                    for (std::int32_t j_panel = 0; j_panel < j_panel_count; ++j_panel) {
                        const std::int32_t jj = b_j_starts[j_panel];
                        const std::int32_t n_len = b_n_lens[j_panel];
                        const double* b_pack = b_slab.data() + b_offsets[j_panel];
                        for (std::int32_t i_rel = 0; i_rel < i_len; i_rel += 6) {
                            const std::int32_t i_tile = std::min(6, i_len - i_rel);
                            for (std::int32_t j_rel = 0; j_rel < n_len; j_rel += 8) {
                                const std::int32_t j_tile =
                                    std::min(8, n_len - j_rel);
                                if (i_tile == 6 && j_tile == 8) {
                                    if (beta0_block) {
                                        micro_f64_6x8_gemm_beta0(
                                            k_len,
                                            n,
                                            n_len,
                                            ii,
                                            jj,
                                            i_rel,
                                            j_rel,
                                            a_pack.data(),
                                            b_pack,
                                            c);
                                    } else {
                                        micro_f64_6x8_gemm(
                                            k_len,
                                            n,
                                            n_len,
                                            ii,
                                            jj,
                                            i_rel,
                                            j_rel,
                                            a_pack.data(),
                                            b_pack,
                                            c);
                                    }
                                } else {
                                    if (beta0_block) {
                                        scalar_tile_f64_6_beta0(
                                            k_len,
                                            n,
                                            n_len,
                                            ii,
                                            jj,
                                            i_rel,
                                            j_rel,
                                            i_tile,
                                            j_tile,
                                            a_pack.data(),
                                            b_pack,
                                            c);
                                    } else {
                                        scalar_tile_f64_6(
                                            k_len,
                                            n,
                                            n_len,
                                            ii,
                                            jj,
                                            i_rel,
                                            j_rel,
                                            i_tile,
                                            j_tile,
                                            a_pack.data(),
                                            b_pack,
                                            c);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void run_f64_6x8_packc_beta0(const std::int32_t m,
                             const std::int32_t k,
                             const std::int32_t n,
                             const double* a,
                             const double* b,
                             double* c,
                             const std::int32_t mc,
                             const std::int32_t kc,
                             const std::int32_t nc,
                             const bool dynamic_schedule) {
    const std::int32_t a_pack_rows = ((mc + 5) / 6) * 6;

    for (std::int32_t jj = 0; jj < n; jj += nc) {
        const std::int32_t n_len = std::min(nc, n - jj);
        std::vector<double> b_panel(k * n_len);

#pragma omp parallel
        {
            if (dynamic_schedule) {
#pragma omp for schedule(dynamic)
                for (std::int32_t kk_pack = 0; kk_pack < k; kk_pack += kc) {
                    const std::int32_t k_pack_len = std::min(kc, k - kk_pack);
                    pack_b_f64(
                        n,
                        kk_pack,
                        jj,
                        k_pack_len,
                        n_len,
                        b,
                        b_panel.data() + kk_pack * n_len);
                }
            } else {
#pragma omp for schedule(static)
                for (std::int32_t kk_pack = 0; kk_pack < k; kk_pack += kc) {
                    const std::int32_t k_pack_len = std::min(kc, k - kk_pack);
                    pack_b_f64(
                        n,
                        kk_pack,
                        jj,
                        k_pack_len,
                        n_len,
                        b,
                        b_panel.data() + kk_pack * n_len);
                }
            }

            std::vector<double> a_pack(a_pack_rows * kc);
            std::vector<double> c_panel(mc * n_len);
            if (dynamic_schedule) {
#pragma omp for schedule(dynamic)
                for (std::int32_t ii = 0; ii < m; ii += mc) {
                    const std::int32_t i_len = std::min(mc, m - ii);
                    for (std::int32_t kk = 0; kk < k; kk += kc) {
                        const std::int32_t k_len = std::min(kc, k - kk);
                        const double* b_pack = b_panel.data() + kk * n_len;
                        pack_a_f64_6(k, ii, kk, i_len, k_len, a, a_pack.data());
                        for (std::int32_t i_rel = 0; i_rel < i_len; i_rel += 6) {
                            const std::int32_t i_tile = std::min(6, i_len - i_rel);
                            for (std::int32_t j_rel = 0; j_rel < n_len; j_rel += 8) {
                                const std::int32_t j_tile =
                                    std::min(8, n_len - j_rel);
                                if (i_tile == 6 && j_tile == 8) {
                                    if (kk == 0) {
                                        micro_f64_6x8_packc_beta0(
                                            k_len,
                                            n_len,
                                            i_rel,
                                            j_rel,
                                            a_pack.data(),
                                            b_pack,
                                            c_panel.data());
                                    } else {
                                        micro_f64_6x8_packc_accum(
                                            k_len,
                                            n_len,
                                            i_rel,
                                            j_rel,
                                            a_pack.data(),
                                            b_pack,
                                            c_panel.data());
                                    }
                                } else {
                                    if (kk == 0) {
                                        scalar_tile_f64_6_packc_beta0(
                                            k_len,
                                            n_len,
                                            i_rel,
                                            j_rel,
                                            i_tile,
                                            j_tile,
                                            a_pack.data(),
                                            b_pack,
                                            c_panel.data());
                                    } else {
                                        scalar_tile_f64_6_packc_accum(
                                            k_len,
                                            n_len,
                                            i_rel,
                                            j_rel,
                                            i_tile,
                                            j_tile,
                                            a_pack.data(),
                                            b_pack,
                                            c_panel.data());
                                    }
                                }
                            }
                        }
                    }
                    store_c_panel_f64(n, ii, jj, i_len, n_len, c_panel.data(), c);
                }
            } else {
#pragma omp for schedule(static)
                for (std::int32_t ii = 0; ii < m; ii += mc) {
                    const std::int32_t i_len = std::min(mc, m - ii);
                    for (std::int32_t kk = 0; kk < k; kk += kc) {
                        const std::int32_t k_len = std::min(kc, k - kk);
                        const double* b_pack = b_panel.data() + kk * n_len;
                        pack_a_f64_6(k, ii, kk, i_len, k_len, a, a_pack.data());
                        for (std::int32_t i_rel = 0; i_rel < i_len; i_rel += 6) {
                            const std::int32_t i_tile = std::min(6, i_len - i_rel);
                            for (std::int32_t j_rel = 0; j_rel < n_len; j_rel += 8) {
                                const std::int32_t j_tile =
                                    std::min(8, n_len - j_rel);
                                if (i_tile == 6 && j_tile == 8) {
                                    if (kk == 0) {
                                        micro_f64_6x8_packc_beta0(
                                            k_len,
                                            n_len,
                                            i_rel,
                                            j_rel,
                                            a_pack.data(),
                                            b_pack,
                                            c_panel.data());
                                    } else {
                                        micro_f64_6x8_packc_accum(
                                            k_len,
                                            n_len,
                                            i_rel,
                                            j_rel,
                                            a_pack.data(),
                                            b_pack,
                                            c_panel.data());
                                    }
                                } else {
                                    if (kk == 0) {
                                        scalar_tile_f64_6_packc_beta0(
                                            k_len,
                                            n_len,
                                            i_rel,
                                            j_rel,
                                            i_tile,
                                            j_tile,
                                            a_pack.data(),
                                            b_pack,
                                            c_panel.data());
                                    } else {
                                        scalar_tile_f64_6_packc_accum(
                                            k_len,
                                            n_len,
                                            i_rel,
                                            j_rel,
                                            i_tile,
                                            j_tile,
                                            a_pack.data(),
                                            b_pack,
                                            c_panel.data());
                                    }
                                }
                            }
                        }
                    }
                    store_c_panel_f64(n, ii, jj, i_len, n_len, c_panel.data(), c);
                }
            }
        }
    }
}

}  // namespace

// FP64 register-topology candidate catalog.
//
// These compact-tile microkernels are intentionally separate from the public
// GEMM path. They operate on already-packed A/B panels and a compact row-major
// C tile so scripts/tune_cpp_register_topology.py can rank arithmetic codegen
// without coupling results to MC/KC/NC, cleanup handling, or wrapper layout.
//
// A layout: a_pack[p * MR + row]
// B layout: b_pack[p * NR + col]
// C layout: c_tile[row * NR + col]
//
// Naming: the u1/u2/u3 suffix is only the K-loop unroll factor. For AVX2 FP64,
// NR is split into 4-lane YMM column groups: NR=8 means two groups, NR=12 means
// three. Candidate promotion depends on assembly proving those 256-bit groups
// became FMA hot-loop work rather than split multiply/add or K-vectorized code.

#define GEMM_DEFINE_F64_MICRO_U1(NAME, MR, NR)                                   \
extern "C" GEMM_NOINLINE void NAME(                                             \
    const std::int32_t k_len,                                                    \
    const double* a_pack,                                                        \
    const double* b_pack,                                                        \
    double* c_tile) {                                                            \
    double acc[MR][NR];                                                          \
    for (std::int32_t row = 0; row < MR; ++row) {                                \
        const std::int32_t c_base = row * NR;                                    \
        _Pragma("omp simd")                                                     \
        for (std::int32_t col = 0; col < NR; ++col) {                            \
            acc[row][col] = c_tile[c_base + col];                                \
        }                                                                        \
    }                                                                            \
    for (std::int32_t p_rel = 0; p_rel < k_len; ++p_rel) {                       \
        const std::int32_t a_base = p_rel * MR;                                  \
        const std::int32_t b_base = p_rel * NR;                                  \
        for (std::int32_t row = 0; row < MR; ++row) {                            \
            const double a_value = a_pack[a_base + row];                         \
            _Pragma("omp simd")                                                 \
            for (std::int32_t col = 0; col < NR; ++col) {                        \
                acc[row][col] += a_value * b_pack[b_base + col];                 \
            }                                                                    \
        }                                                                        \
    }                                                                            \
    for (std::int32_t row = 0; row < MR; ++row) {                                \
        const std::int32_t c_base = row * NR;                                    \
        _Pragma("omp simd")                                                     \
        for (std::int32_t col = 0; col < NR; ++col) {                            \
            c_tile[c_base + col] = acc[row][col];                                \
        }                                                                        \
    }                                                                            \
}

#define GEMM_DEFINE_F64_MICRO_U2(NAME, MR, NR)                                   \
extern "C" GEMM_NOINLINE void NAME(                                             \
    const std::int32_t k_len,                                                    \
    const double* a_pack,                                                        \
    const double* b_pack,                                                        \
    double* c_tile) {                                                            \
    double acc[MR][NR];                                                          \
    for (std::int32_t row = 0; row < MR; ++row) {                                \
        const std::int32_t c_base = row * NR;                                    \
        _Pragma("omp simd")                                                     \
        for (std::int32_t col = 0; col < NR; ++col) {                            \
            acc[row][col] = c_tile[c_base + col];                                \
        }                                                                        \
    }                                                                            \
    const std::int32_t p_limit = k_len - k_len % 2;                              \
    for (std::int32_t p_rel = 0; p_rel < p_limit; p_rel += 2) {                  \
        const std::int32_t a_base0 = p_rel * MR;                                 \
        const std::int32_t a_base1 = a_base0 + MR;                               \
        const std::int32_t b_base0 = p_rel * NR;                                 \
        const std::int32_t b_base1 = b_base0 + NR;                               \
        for (std::int32_t row = 0; row < MR; ++row) {                            \
            const double a0 = a_pack[a_base0 + row];                             \
            const double a1 = a_pack[a_base1 + row];                             \
            _Pragma("omp simd")                                                 \
            for (std::int32_t col = 0; col < NR; ++col) {                        \
                acc[row][col] += a0 * b_pack[b_base0 + col];                     \
                acc[row][col] += a1 * b_pack[b_base1 + col];                     \
            }                                                                    \
        }                                                                        \
    }                                                                            \
    for (std::int32_t p_rel = p_limit; p_rel < k_len; ++p_rel) {                 \
        const std::int32_t a_base = p_rel * MR;                                  \
        const std::int32_t b_base = p_rel * NR;                                  \
        for (std::int32_t row = 0; row < MR; ++row) {                            \
            const double a_value = a_pack[a_base + row];                         \
            _Pragma("omp simd")                                                 \
            for (std::int32_t col = 0; col < NR; ++col) {                        \
                acc[row][col] += a_value * b_pack[b_base + col];                 \
            }                                                                    \
        }                                                                        \
    }                                                                            \
    for (std::int32_t row = 0; row < MR; ++row) {                                \
        const std::int32_t c_base = row * NR;                                    \
        _Pragma("omp simd")                                                     \
        for (std::int32_t col = 0; col < NR; ++col) {                            \
            c_tile[c_base + col] = acc[row][col];                                \
        }                                                                        \
    }                                                                            \
}

#define GEMM_DEFINE_F64_MICRO_U3(NAME, MR, NR)                                   \
extern "C" GEMM_NOINLINE void NAME(                                             \
    const std::int32_t k_len,                                                    \
    const double* a_pack,                                                        \
    const double* b_pack,                                                        \
    double* c_tile) {                                                            \
    double acc[MR][NR];                                                          \
    for (std::int32_t row = 0; row < MR; ++row) {                                \
        const std::int32_t c_base = row * NR;                                    \
        _Pragma("omp simd")                                                     \
        for (std::int32_t col = 0; col < NR; ++col) {                            \
            acc[row][col] = c_tile[c_base + col];                                \
        }                                                                        \
    }                                                                            \
    const std::int32_t p_limit = k_len - k_len % 3;                              \
    for (std::int32_t p_rel = 0; p_rel < p_limit; p_rel += 3) {                  \
        const std::int32_t a_base0 = p_rel * MR;                                 \
        const std::int32_t a_base1 = a_base0 + MR;                               \
        const std::int32_t a_base2 = a_base1 + MR;                               \
        const std::int32_t b_base0 = p_rel * NR;                                 \
        const std::int32_t b_base1 = b_base0 + NR;                               \
        const std::int32_t b_base2 = b_base1 + NR;                               \
        for (std::int32_t row = 0; row < MR; ++row) {                            \
            const double a0 = a_pack[a_base0 + row];                             \
            const double a1 = a_pack[a_base1 + row];                             \
            const double a2 = a_pack[a_base2 + row];                             \
            _Pragma("omp simd")                                                 \
            for (std::int32_t col = 0; col < NR; ++col) {                        \
                acc[row][col] += a0 * b_pack[b_base0 + col];                     \
                acc[row][col] += a1 * b_pack[b_base1 + col];                     \
                acc[row][col] += a2 * b_pack[b_base2 + col];                     \
            }                                                                    \
        }                                                                        \
    }                                                                            \
    for (std::int32_t p_rel = p_limit; p_rel < k_len; ++p_rel) {                 \
        const std::int32_t a_base = p_rel * MR;                                  \
        const std::int32_t b_base = p_rel * NR;                                  \
        for (std::int32_t row = 0; row < MR; ++row) {                            \
            const double a_value = a_pack[a_base + row];                         \
            _Pragma("omp simd")                                                 \
            for (std::int32_t col = 0; col < NR; ++col) {                        \
                acc[row][col] += a_value * b_pack[b_base + col];                 \
            }                                                                    \
        }                                                                        \
    }                                                                            \
    for (std::int32_t row = 0; row < MR; ++row) {                                \
        const std::int32_t c_base = row * NR;                                    \
        _Pragma("omp simd")                                                     \
        for (std::int32_t col = 0; col < NR; ++col) {                            \
            c_tile[c_base + col] = acc[row][col];                                \
        }                                                                        \
    }                                                                            \
}

GEMM_DEFINE_F64_MICRO_U1(micro_f64_4x8_current_u1, 4, 8)
GEMM_DEFINE_F64_MICRO_U2(micro_f64_4x8_current_u2, 4, 8)
GEMM_DEFINE_F64_MICRO_U3(micro_f64_4x8_current_u3, 4, 8)
GEMM_DEFINE_F64_MICRO_U1(micro_f64_8x4_u1, 8, 4)
GEMM_DEFINE_F64_MICRO_U2(micro_f64_8x4_u2, 8, 4)
GEMM_DEFINE_F64_MICRO_U3(micro_f64_8x4_u3, 8, 4)
GEMM_DEFINE_F64_MICRO_U1(micro_f64_6x8_u1, 6, 8)
GEMM_DEFINE_F64_MICRO_U2(micro_f64_6x8_u2, 6, 8)
GEMM_DEFINE_F64_MICRO_U3(micro_f64_6x8_u3, 6, 8)
GEMM_DEFINE_F64_MICRO_U1(micro_f64_4x12_u1, 4, 12)
GEMM_DEFINE_F64_MICRO_U2(micro_f64_4x12_u2, 4, 12)
GEMM_DEFINE_F64_MICRO_U3(micro_f64_4x12_u3, 4, 12)
GEMM_DEFINE_F64_MICRO_U1(micro_f64_6x4_u1, 6, 4)
GEMM_DEFINE_F64_MICRO_U2(micro_f64_6x4_u2, 6, 4)
GEMM_DEFINE_F64_MICRO_U3(micro_f64_6x4_u3, 6, 4)
GEMM_DEFINE_F64_MICRO_U1(micro_f64_4x4_u1, 4, 4)
GEMM_DEFINE_F64_MICRO_U2(micro_f64_4x4_u2, 4, 4)
GEMM_DEFINE_F64_MICRO_U3(micro_f64_4x4_u3, 4, 4)

extern "C" GEMM_NOINLINE void micro_f64_4x8_fortran_like_u2(
    const std::int32_t k_len,
    const double* a_pack,
    const double* b_pack,
    double* c_tile) {
    double acc[4][8];
    for (std::int32_t row = 0; row < 4; ++row) {
        const std::int32_t c_base = row * 8;
#pragma omp simd
        for (std::int32_t col = 0; col < 8; ++col) {
            acc[row][col] = c_tile[c_base + col];
        }
    }

    const std::int32_t p_limit = k_len - k_len % 2;
    for (std::int32_t p_rel = 0; p_rel < p_limit; p_rel += 2) {
        const std::int32_t a_base0 = p_rel * 4;
        const std::int32_t a_base1 = a_base0 + 4;
        const std::int32_t b_base0 = p_rel * 8;
        const std::int32_t b_base1 = b_base0 + 8;
        for (std::int32_t row = 0; row < 4; ++row) {
            const double a0 = a_pack[a_base0 + row];
            const double a1 = a_pack[a_base1 + row];
#pragma omp simd
            for (std::int32_t col = 0; col < 8; ++col) {
                acc[row][col] +=
                    a0 * b_pack[b_base0 + col] + a1 * b_pack[b_base1 + col];
            }
        }
    }
    for (std::int32_t p_rel = p_limit; p_rel < k_len; ++p_rel) {
        const std::int32_t a_base = p_rel * 4;
        const std::int32_t b_base = p_rel * 8;
        for (std::int32_t row = 0; row < 4; ++row) {
            const double a_value = a_pack[a_base + row];
#pragma omp simd
            for (std::int32_t col = 0; col < 8; ++col) {
                acc[row][col] += a_value * b_pack[b_base + col];
            }
        }
    }

    for (std::int32_t row = 0; row < 4; ++row) {
        const std::int32_t c_base = row * 8;
#pragma omp simd
        for (std::int32_t col = 0; col < 8; ++col) {
            c_tile[c_base + col] = acc[row][col];
        }
    }
}

#define GEMM_DEFINE_F64_BENCH(NAME, MICRO, MR, NR)                               \
extern "C" GEMM_NOINLINE void NAME(                                             \
    const std::int32_t iterations,                                               \
    const std::int32_t k_len,                                                    \
    const double* a_pack,                                                        \
    const double* b_pack,                                                        \
    double* c_tile) {                                                            \
    for (std::int32_t iter = 0; iter < iterations; ++iter) {                     \
        MICRO(k_len, a_pack, b_pack, c_tile);                                    \
    }                                                                            \
}

GEMM_DEFINE_F64_BENCH(bench_f64_4x8_current_u1,
                      micro_f64_4x8_current_u1,
                      4,
                      8)
GEMM_DEFINE_F64_BENCH(bench_f64_4x8_current_u2,
                      micro_f64_4x8_current_u2,
                      4,
                      8)
GEMM_DEFINE_F64_BENCH(bench_f64_4x8_current_u3,
                      micro_f64_4x8_current_u3,
                      4,
                      8)
GEMM_DEFINE_F64_BENCH(bench_f64_8x4_u1, micro_f64_8x4_u1, 8, 4)
GEMM_DEFINE_F64_BENCH(bench_f64_8x4_u2, micro_f64_8x4_u2, 8, 4)
GEMM_DEFINE_F64_BENCH(bench_f64_8x4_u3, micro_f64_8x4_u3, 8, 4)
GEMM_DEFINE_F64_BENCH(bench_f64_6x8_u1, micro_f64_6x8_u1, 6, 8)
GEMM_DEFINE_F64_BENCH(bench_f64_6x8_u2, micro_f64_6x8_u2, 6, 8)
GEMM_DEFINE_F64_BENCH(bench_f64_6x8_u3, micro_f64_6x8_u3, 6, 8)
GEMM_DEFINE_F64_BENCH(bench_f64_4x12_u1, micro_f64_4x12_u1, 4, 12)
GEMM_DEFINE_F64_BENCH(bench_f64_4x12_u2, micro_f64_4x12_u2, 4, 12)
GEMM_DEFINE_F64_BENCH(bench_f64_4x12_u3, micro_f64_4x12_u3, 4, 12)
GEMM_DEFINE_F64_BENCH(bench_f64_6x4_u1, micro_f64_6x4_u1, 6, 4)
GEMM_DEFINE_F64_BENCH(bench_f64_6x4_u2, micro_f64_6x4_u2, 6, 4)
GEMM_DEFINE_F64_BENCH(bench_f64_6x4_u3, micro_f64_6x4_u3, 6, 4)
GEMM_DEFINE_F64_BENCH(bench_f64_4x4_u1, micro_f64_4x4_u1, 4, 4)
GEMM_DEFINE_F64_BENCH(bench_f64_4x4_u2, micro_f64_4x4_u2, 4, 4)
GEMM_DEFINE_F64_BENCH(bench_f64_4x4_u3, micro_f64_4x4_u3, 4, 4)
GEMM_DEFINE_F64_BENCH(bench_f64_4x8_fortran_like_u2,
                      micro_f64_4x8_fortran_like_u2,
                      4,
                      8)

#undef GEMM_DEFINE_F64_BENCH
#undef GEMM_DEFINE_F64_MICRO_U3
#undef GEMM_DEFINE_F64_MICRO_U2
#undef GEMM_DEFINE_F64_MICRO_U1

extern "C" void gemm_cpp_experimental_f32_p_nosmt(const std::int32_t m,
                                                const std::int32_t k,
                                                const std::int32_t n,
                                                const float* a,
                                                const float* b,
                                                float* c) {
    run_f32_8x8(m, k, n, a, b, c, 256, 256, 256, false);
}

extern "C" void gemm_cpp_experimental_f32_p_smt(const std::int32_t m,
                                              const std::int32_t k,
                                              const std::int32_t n,
                                              const float* a,
                                              const float* b,
                                              float* c) {
    run_f32_8x8(m, k, n, a, b, c, 256, 256, 128, false);
}

extern "C" void gemm_cpp_experimental_f32_e(const std::int32_t m,
                                          const std::int32_t k,
                                          const std::int32_t n,
                                          const float* a,
                                          const float* b,
                                          float* c) {
    run_f32_8x8(m, k, n, a, b, c, 128, 256, 128, false);
}

extern "C" void gemm_cpp_experimental_f32_p_nosmt_e_mixed(
    const std::int32_t m,
    const std::int32_t k,
    const std::int32_t n,
    const float* a,
    const float* b,
    float* c) {
    run_f32_8x8(m, k, n, a, b, c, 128, 256, 128, true);
}

extern "C" void gemm_cpp_experimental_f32_p_smt_e_mixed(const std::int32_t m,
                                                      const std::int32_t k,
                                                      const std::int32_t n,
                                                      const float* a,
                                                      const float* b,
                                                      float* c) {
    run_f32_8x8(m, k, n, a, b, c, 256, 256, 128, true);
}

extern "C" void gemm_cpp_experimental_f64_p_nosmt(const std::int32_t m,
                                                const std::int32_t k,
                                                const std::int32_t n,
                                                const double* a,
                                                const double* b,
                                                double* c) {
    run_f64_6x8_beta0_first_k(m, k, n, a, b, c, 192, 256, 128, false);
}

extern "C" void gemm_cpp_experimental_f64_p_smt(const std::int32_t m,
                                              const std::int32_t k,
                                              const std::int32_t n,
                                              const double* a,
                                              const double* b,
                                              double* c) {
    run_f64_6x8(m, k, n, a, b, c, 192, 256, 128, false);
}

extern "C" void gemm_cpp_experimental_f64_e(const std::int32_t m,
                                          const std::int32_t k,
                                          const std::int32_t n,
                                          const double* a,
                                          const double* b,
                                          double* c) {
    run_f64_6x8(m, k, n, a, b, c, 288, 256, 64, false);
}

extern "C" void gemm_cpp_experimental_f64_p_nosmt_e_mixed(
    const std::int32_t m,
    const std::int32_t k,
    const std::int32_t n,
    const double* a,
    const double* b,
    double* c) {
    run_f64_6x8(m, k, n, a, b, c, 288, 256, 64, true);
}

extern "C" void gemm_cpp_experimental_f64_p_smt_e_mixed(const std::int32_t m,
                                                      const std::int32_t k,
                                                      const std::int32_t n,
                                                      const double* a,
                                                      const double* b,
                                                      double* c) {
    run_f64_6x8(m, k, n, a, b, c, 288, 256, 64, true);
}

#undef GEMM_NOINLINE
