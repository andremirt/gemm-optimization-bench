module gemm_experimental_wrappers
    use, intrinsic :: iso_c_binding, only: c_float, c_double, c_int
    implicit none

    ! FP64 IFX register-topology candidate catalog.
    !
    ! The p-nosmt Fortran experimental path is tuned in two stages:
    ! first isolate register topology with scripts/tune_fortran_register_topology.py,
    ! then tune MC/KC/NC with scripts/tune_fortran_cache_blocks.py after a
    ! register winner is wired into gemm_experimental_f64_p_nosmt.
    !
    ! Candidate families investigated for FP64 packed compact tiles are
    ! generated as isolated register-topology microbenchmarks with explicit
    ! 4-wide FP64 lane groups, matching the source shape that IFX compiles well
    ! for the optimized 4x8_u2 kernel:
    !   4x4, 6x4, 8x4, 10x4, 12x4,
    !   4x8, 6x8, 4x12, and 8x8 as a u1 stress candidate.
    ! Scalar K-loop unroll variants u1/u2/u3 are measured where register
    ! pressure allows. Existing run_f64_4x8, run_f64_8x4, and
    ! run_f64_4x8_bgroup4 remain documented comparison paths.
    !
    ! The UI-exposed p-nosmt path must not be changed directly from isolated
    ! timing alone; finalists require large full-GEMM validation first.
    !
    ! Current IFX f64 p-nosmt measured path:
    !   register topology: 4x8_u1
    !   block constants:   MC=256, KC=256, NC=128
contains
    subroutine gemm_experimental_f32_p_nosmt(m, k, n, a, b, c) bind(C, name="gemm_experimental_f32_p_nosmt")
        integer(c_int), value, intent(in) :: m, k, n
        real(c_float), intent(in) :: a(*), b(*)
        real(c_float), intent(inout) :: c(*)
        call run_f32_8x8(m, k, n, a, b, c, 256_c_int, 256_c_int, 256_c_int)
    end subroutine gemm_experimental_f32_p_nosmt

    subroutine gemm_experimental_f32_p_smt(m, k, n, a, b, c) bind(C, name="gemm_experimental_f32_p_smt")
        integer(c_int), value, intent(in) :: m, k, n
        real(c_float), intent(in) :: a(*), b(*)
        real(c_float), intent(inout) :: c(*)
        call run_f32_8x8(m, k, n, a, b, c, 256_c_int, 256_c_int, 128_c_int)
    end subroutine gemm_experimental_f32_p_smt

    subroutine gemm_experimental_f32_e(m, k, n, a, b, c) bind(C, name="gemm_experimental_f32_e")
        integer(c_int), value, intent(in) :: m, k, n
        real(c_float), intent(in) :: a(*), b(*)
        real(c_float), intent(inout) :: c(*)
        call run_f32_8x8(m, k, n, a, b, c, 128_c_int, 256_c_int, 128_c_int)
    end subroutine gemm_experimental_f32_e

    subroutine gemm_experimental_f32_p_nosmt_e_mixed(m, k, n, a, b, c) bind(C, name="gemm_experimental_f32_p_nosmt_e_mixed")
        integer(c_int), value, intent(in) :: m, k, n
        real(c_float), intent(in) :: a(*), b(*)
        real(c_float), intent(inout) :: c(*)
        call run_f32_8x8_dynamic(m, k, n, a, b, c, 128_c_int, 256_c_int, 128_c_int)
    end subroutine gemm_experimental_f32_p_nosmt_e_mixed

    subroutine gemm_experimental_f32_p_smt_e_mixed(m, k, n, a, b, c) bind(C, name="gemm_experimental_f32_p_smt_e_mixed")
        integer(c_int), value, intent(in) :: m, k, n
        real(c_float), intent(in) :: a(*), b(*)
        real(c_float), intent(inout) :: c(*)
        call run_f32_8x8_dynamic(m, k, n, a, b, c, 256_c_int, 256_c_int, 128_c_int)
    end subroutine gemm_experimental_f32_p_smt_e_mixed

    subroutine gemm_experimental_f64_p_nosmt(m, k, n, a, b, c) bind(C, name="gemm_experimental_f64_p_nosmt")
        integer(c_int), value, intent(in) :: m, k, n
        real(c_double), intent(in) :: a(*), b(*)
        real(c_double), intent(inout) :: c(*)
        call run_f64_4x8_u1(m, k, n, a, b, c, 256_c_int, 256_c_int, 128_c_int)
    end subroutine gemm_experimental_f64_p_nosmt

    subroutine gemm_experimental_f64_p_smt(m, k, n, a, b, c) bind(C, name="gemm_experimental_f64_p_smt")
        integer(c_int), value, intent(in) :: m, k, n
        real(c_double), intent(in) :: a(*), b(*)
        real(c_double), intent(inout) :: c(*)
        call run_f64_4x8(m, k, n, a, b, c, 256_c_int, 256_c_int, 64_c_int)
    end subroutine gemm_experimental_f64_p_smt

    subroutine gemm_experimental_f64_e(m, k, n, a, b, c) bind(C, name="gemm_experimental_f64_e")
        integer(c_int), value, intent(in) :: m, k, n
        real(c_double), intent(in) :: a(*), b(*)
        real(c_double), intent(inout) :: c(*)
        call run_f64_4x8(m, k, n, a, b, c, 128_c_int, 128_c_int, 128_c_int)
    end subroutine gemm_experimental_f64_e

    subroutine gemm_experimental_f64_p_nosmt_e_mixed(m, k, n, a, b, c) bind(C, name="gemm_experimental_f64_p_nosmt_e_mixed")
        integer(c_int), value, intent(in) :: m, k, n
        real(c_double), intent(in) :: a(*), b(*)
        real(c_double), intent(inout) :: c(*)
        call run_f64_4x8_dynamic(m, k, n, a, b, c, 128_c_int, 128_c_int, 128_c_int)
    end subroutine gemm_experimental_f64_p_nosmt_e_mixed

    subroutine gemm_experimental_f64_p_smt_e_mixed(m, k, n, a, b, c) bind(C, name="gemm_experimental_f64_p_smt_e_mixed")
        integer(c_int), value, intent(in) :: m, k, n
        real(c_double), intent(in) :: a(*), b(*)
        real(c_double), intent(inout) :: c(*)
        call run_f64_4x8_dynamic(m, k, n, a, b, c, 256_c_int, 256_c_int, 64_c_int)
    end subroutine gemm_experimental_f64_p_smt_e_mixed

    subroutine run_f32_8x8(m, k, n, a, b, c, mc, kc, nc)
        integer(c_int), intent(in) :: m, k, n, mc, kc, nc
        real(c_float), intent(in) :: a(*), b(*)
        real(c_float), intent(inout) :: c(*)
        real(c_float), allocatable :: a_pack(:), b_slab(:)
        integer(c_int), allocatable :: b_offsets(:), b_j_starts(:), b_n_lens(:)
        integer(c_int) :: ii, kk, jj, i_len, k_len, n_len
        integer(c_int) :: i_rel, j_rel, i_tile, j_tile
        integer(c_int) :: j_panel, j_panel_count, b_offset, next_b_offset

        j_panel_count = (n + nc - 1) / nc

        do kk = 1, k, kc
            k_len = min(kc, k - kk + 1)
            allocate(b_slab(k_len * n))
            allocate(b_offsets(j_panel_count), b_j_starts(j_panel_count), &
                b_n_lens(j_panel_count))

            next_b_offset = 1
            do j_panel = 1, j_panel_count
                jj = 1 + (j_panel - 1) * nc
                n_len = min(nc, n - jj + 1)
                b_offsets(j_panel) = next_b_offset
                b_j_starts(j_panel) = jj
                b_n_lens(j_panel) = n_len
                next_b_offset = next_b_offset + k_len * n_len
            end do

            !$omp parallel private(a_pack, ii, jj, i_len, n_len, i_rel, j_rel, &
            !$omp& i_tile, j_tile, j_panel, b_offset)
            !$omp do schedule(static)
            do j_panel = 1, j_panel_count
                jj = b_j_starts(j_panel)
                n_len = b_n_lens(j_panel)
                b_offset = b_offsets(j_panel)
                call pack_b_f32(k, n, kk, jj, k_len, n_len, b, b_slab(b_offset))
            end do
            !$omp end do

            allocate(a_pack(mc * kc))
            !$omp do schedule(static)
            do ii = 1, m, mc
                i_len = min(mc, m - ii + 1)
                call pack_a_f32(m, k, ii, kk, i_len, k_len, a, a_pack)
                do j_panel = 1, j_panel_count
                    jj = b_j_starts(j_panel)
                    n_len = b_n_lens(j_panel)
                    b_offset = b_offsets(j_panel)
                    do i_rel = 1, i_len, 8
                        i_tile = min(8_c_int, i_len - i_rel + 1)
                        do j_rel = 1, n_len, 8
                            j_tile = min(8_c_int, n_len - j_rel + 1)
                            if (i_tile == 8 .and. j_tile == 8) then
                                call micro_f32_8x8(k_len, n, n_len, ii, jj, &
                                    i_rel, j_rel, a_pack, b_slab(b_offset), c)
                            else
                                call scalar_tile_f32(k_len, n, n_len, ii, jj, &
                                    i_rel, j_rel, i_tile, j_tile, a_pack, &
                                    b_slab(b_offset), c)
                            end if
                        end do
                    end do
                end do
            end do
            !$omp end do
            deallocate(a_pack)
            !$omp end parallel

            deallocate(b_slab, b_offsets, b_j_starts, b_n_lens)
        end do
    end subroutine run_f32_8x8

    subroutine run_f32_8x8_dynamic(m, k, n, a, b, c, mc, kc, nc)
        integer(c_int), intent(in) :: m, k, n, mc, kc, nc
        real(c_float), intent(in) :: a(*), b(*)
        real(c_float), intent(inout) :: c(*)
        real(c_float), allocatable :: a_pack(:), b_slab(:)
        integer(c_int), allocatable :: b_offsets(:), b_j_starts(:), b_n_lens(:)
        integer(c_int) :: ii, kk, jj, i_len, k_len, n_len
        integer(c_int) :: i_rel, j_rel, i_tile, j_tile
        integer(c_int) :: j_panel, j_panel_count, b_offset, next_b_offset

        j_panel_count = (n + nc - 1) / nc

        do kk = 1, k, kc
            k_len = min(kc, k - kk + 1)
            allocate(b_slab(k_len * n))
            allocate(b_offsets(j_panel_count), b_j_starts(j_panel_count), &
                b_n_lens(j_panel_count))

            next_b_offset = 1
            do j_panel = 1, j_panel_count
                jj = 1 + (j_panel - 1) * nc
                n_len = min(nc, n - jj + 1)
                b_offsets(j_panel) = next_b_offset
                b_j_starts(j_panel) = jj
                b_n_lens(j_panel) = n_len
                next_b_offset = next_b_offset + k_len * n_len
            end do

            !$omp parallel private(a_pack, ii, jj, i_len, n_len, i_rel, j_rel, &
            !$omp& i_tile, j_tile, j_panel, b_offset)
            !$omp do schedule(dynamic)
            do j_panel = 1, j_panel_count
                jj = b_j_starts(j_panel)
                n_len = b_n_lens(j_panel)
                b_offset = b_offsets(j_panel)
                call pack_b_f32(k, n, kk, jj, k_len, n_len, b, b_slab(b_offset))
            end do
            !$omp end do

            allocate(a_pack(mc * kc))
            !$omp do schedule(dynamic)
            do ii = 1, m, mc
                i_len = min(mc, m - ii + 1)
                call pack_a_f32(m, k, ii, kk, i_len, k_len, a, a_pack)
                do j_panel = 1, j_panel_count
                    jj = b_j_starts(j_panel)
                    n_len = b_n_lens(j_panel)
                    b_offset = b_offsets(j_panel)
                    do i_rel = 1, i_len, 8
                        i_tile = min(8_c_int, i_len - i_rel + 1)
                        do j_rel = 1, n_len, 8
                            j_tile = min(8_c_int, n_len - j_rel + 1)
                            if (i_tile == 8 .and. j_tile == 8) then
                                call micro_f32_8x8(k_len, n, n_len, ii, jj, &
                                    i_rel, j_rel, a_pack, b_slab(b_offset), c)
                            else
                                call scalar_tile_f32(k_len, n, n_len, ii, jj, &
                                    i_rel, j_rel, i_tile, j_tile, a_pack, &
                                    b_slab(b_offset), c)
                            end if
                        end do
                    end do
                end do
            end do
            !$omp end do
            deallocate(a_pack)
            !$omp end parallel

            deallocate(b_slab, b_offsets, b_j_starts, b_n_lens)
        end do
    end subroutine run_f32_8x8_dynamic

    subroutine run_f64_8x4(m, k, n, a, b, c, mc, kc, nc)
        integer(c_int), intent(in) :: m, k, n, mc, kc, nc
        real(c_double), intent(in) :: a(*), b(*)
        real(c_double), intent(inout) :: c(*)
        real(c_double), allocatable :: a_pack(:), b_slab(:)
        integer(c_int), allocatable :: b_offsets(:), b_j_starts(:), b_n_lens(:)
        integer(c_int) :: ii, kk, jj, i_len, k_len, n_len
        integer(c_int) :: i_rel, j_rel, i_tile, j_tile
        integer(c_int) :: j_panel, j_panel_count, b_offset, next_b_offset

        j_panel_count = (n + nc - 1) / nc

        do kk = 1, k, kc
            k_len = min(kc, k - kk + 1)
            allocate(b_slab(k_len * n))
            allocate(b_offsets(j_panel_count), b_j_starts(j_panel_count), &
                b_n_lens(j_panel_count))

            next_b_offset = 1
            do j_panel = 1, j_panel_count
                jj = 1 + (j_panel - 1) * nc
                n_len = min(nc, n - jj + 1)
                b_offsets(j_panel) = next_b_offset
                b_j_starts(j_panel) = jj
                b_n_lens(j_panel) = n_len
                next_b_offset = next_b_offset + k_len * n_len
            end do

            !$omp parallel private(a_pack, ii, jj, i_len, n_len, i_rel, j_rel, &
            !$omp& i_tile, j_tile, j_panel, b_offset)
            !$omp do schedule(static)
            do j_panel = 1, j_panel_count
                jj = b_j_starts(j_panel)
                n_len = b_n_lens(j_panel)
                b_offset = b_offsets(j_panel)
                call pack_b_f64(k, n, kk, jj, k_len, n_len, b, b_slab(b_offset))
            end do
            !$omp end do

            allocate(a_pack(mc * kc))
            !$omp do schedule(static)
            do ii = 1, m, mc
                i_len = min(mc, m - ii + 1)
                call pack_a_f64(m, k, ii, kk, i_len, k_len, a, a_pack)
                do j_panel = 1, j_panel_count
                    jj = b_j_starts(j_panel)
                    n_len = b_n_lens(j_panel)
                    b_offset = b_offsets(j_panel)
                    do i_rel = 1, i_len, 8
                        i_tile = min(8_c_int, i_len - i_rel + 1)
                        do j_rel = 1, n_len, 4
                            j_tile = min(4_c_int, n_len - j_rel + 1)
                            if (i_tile == 8 .and. j_tile == 4) then
                                call micro_f64_8x4(k_len, n, n_len, ii, jj, &
                                    i_rel, j_rel, a_pack, b_slab(b_offset), c)
                            else
                                call scalar_tile_f64(k_len, n, n_len, ii, jj, &
                                    i_rel, j_rel, i_tile, j_tile, a_pack, &
                                    b_slab(b_offset), c)
                            end if
                        end do
                    end do
                end do
            end do
            !$omp end do
            deallocate(a_pack)
            !$omp end parallel

            deallocate(b_slab, b_offsets, b_j_starts, b_n_lens)
        end do
    end subroutine run_f64_8x4

    subroutine run_f64_4x8(m, k, n, a, b, c, mc, kc, nc)
        integer(c_int), intent(in) :: m, k, n, mc, kc, nc
        real(c_double), intent(in) :: a(*), b(*)
        real(c_double), intent(inout) :: c(*)
        real(c_double), allocatable :: a_pack(:), b_slab(:)
        integer(c_int), allocatable :: b_offsets(:), b_j_starts(:), b_n_lens(:)
        integer(c_int) :: ii, kk, jj, i_len, k_len, n_len
        integer(c_int) :: i_rel, j_rel, i_tile, j_tile
        integer(c_int) :: j_panel, j_panel_count, b_offset, next_b_offset

        j_panel_count = (n + nc - 1) / nc

        do kk = 1, k, kc
            k_len = min(kc, k - kk + 1)
            allocate(b_slab(k_len * n))
            allocate(b_offsets(j_panel_count), b_j_starts(j_panel_count), &
                b_n_lens(j_panel_count))

            next_b_offset = 1
            do j_panel = 1, j_panel_count
                jj = 1 + (j_panel - 1) * nc
                n_len = min(nc, n - jj + 1)
                b_offsets(j_panel) = next_b_offset
                b_j_starts(j_panel) = jj
                b_n_lens(j_panel) = n_len
                next_b_offset = next_b_offset + k_len * n_len
            end do

            !$omp parallel private(a_pack, ii, jj, i_len, n_len, i_rel, j_rel, &
            !$omp& i_tile, j_tile, j_panel, b_offset)
            !$omp do schedule(static)
            do j_panel = 1, j_panel_count
                jj = b_j_starts(j_panel)
                n_len = b_n_lens(j_panel)
                b_offset = b_offsets(j_panel)
                call pack_b_f64(k, n, kk, jj, k_len, n_len, b, b_slab(b_offset))
            end do
            !$omp end do

            allocate(a_pack(mc * kc))
            !$omp do schedule(static)
            do ii = 1, m, mc
                i_len = min(mc, m - ii + 1)
                call pack_a_f64_4(m, k, ii, kk, i_len, k_len, a, a_pack)
                do j_panel = 1, j_panel_count
                    jj = b_j_starts(j_panel)
                    n_len = b_n_lens(j_panel)
                    b_offset = b_offsets(j_panel)
                    do i_rel = 1, i_len, 4
                        i_tile = min(4_c_int, i_len - i_rel + 1)
                        do j_rel = 1, n_len, 8
                            j_tile = min(8_c_int, n_len - j_rel + 1)
                            if (i_tile == 4 .and. j_tile == 8) then
                                call micro_f64_4x8(k_len, n, n_len, ii, jj, &
                                    i_rel, j_rel, a_pack, b_slab(b_offset), c)
                            else
                                call scalar_tile_f64_4(k_len, n, n_len, ii, jj, &
                                    i_rel, j_rel, i_tile, j_tile, a_pack, &
                                    b_slab(b_offset), c)
                            end if
                        end do
                    end do
                end do
            end do
            !$omp end do
            deallocate(a_pack)
            !$omp end parallel

            deallocate(b_slab, b_offsets, b_j_starts, b_n_lens)
        end do
    end subroutine run_f64_4x8

    subroutine run_f64_4x8_u1(m, k, n, a, b, c, mc, kc, nc)
        integer(c_int), intent(in) :: m, k, n, mc, kc, nc
        real(c_double), intent(in) :: a(*), b(*)
        real(c_double), intent(inout) :: c(*)
        real(c_double), allocatable :: a_pack(:), b_slab(:)
        integer(c_int), allocatable :: b_offsets(:), b_j_starts(:), b_n_lens(:)
        integer(c_int) :: ii, kk, jj, i_len, k_len, n_len
        integer(c_int) :: i_rel, j_rel, i_tile, j_tile
        integer(c_int) :: j_panel, j_panel_count, b_offset, next_b_offset

        j_panel_count = (n + nc - 1) / nc

        do kk = 1, k, kc
            k_len = min(kc, k - kk + 1)
            allocate(b_slab(k_len * n))
            allocate(b_offsets(j_panel_count), b_j_starts(j_panel_count), &
                b_n_lens(j_panel_count))

            next_b_offset = 1
            do j_panel = 1, j_panel_count
                jj = 1 + (j_panel - 1) * nc
                n_len = min(nc, n - jj + 1)
                b_offsets(j_panel) = next_b_offset
                b_j_starts(j_panel) = jj
                b_n_lens(j_panel) = n_len
                next_b_offset = next_b_offset + k_len * n_len
            end do

            !$omp parallel private(a_pack, ii, jj, i_len, n_len, i_rel, j_rel, &
            !$omp& i_tile, j_tile, j_panel, b_offset)
            !$omp do schedule(static)
            do j_panel = 1, j_panel_count
                jj = b_j_starts(j_panel)
                n_len = b_n_lens(j_panel)
                b_offset = b_offsets(j_panel)
                call pack_b_f64(k, n, kk, jj, k_len, n_len, b, b_slab(b_offset))
            end do
            !$omp end do

            allocate(a_pack(mc * kc))
            !$omp do schedule(static)
            do ii = 1, m, mc
                i_len = min(mc, m - ii + 1)
                call pack_a_f64_4(m, k, ii, kk, i_len, k_len, a, a_pack)
                do j_panel = 1, j_panel_count
                    jj = b_j_starts(j_panel)
                    n_len = b_n_lens(j_panel)
                    b_offset = b_offsets(j_panel)
                    do i_rel = 1, i_len, 4
                        i_tile = min(4_c_int, i_len - i_rel + 1)
                        do j_rel = 1, n_len, 8
                            j_tile = min(8_c_int, n_len - j_rel + 1)
                            if (i_tile == 4 .and. j_tile == 8) then
                                call micro_f64_4x8_u1(k_len, n, n_len, ii, jj, &
                                    i_rel, j_rel, a_pack, b_slab(b_offset), c)
                            else
                                call scalar_tile_f64_4(k_len, n, n_len, ii, jj, &
                                    i_rel, j_rel, i_tile, j_tile, a_pack, &
                                    b_slab(b_offset), c)
                            end if
                        end do
                    end do
                end do
            end do
            !$omp end do
            deallocate(a_pack)
            !$omp end parallel

            deallocate(b_slab, b_offsets, b_j_starts, b_n_lens)
        end do
    end subroutine run_f64_4x8_u1

    subroutine run_f64_4x8_bgroup4(m, k, n, a, b, c, mc, kc, nc)
        integer(c_int), intent(in) :: m, k, n, mc, kc, nc
        real(c_double), intent(in) :: a(*), b(*)
        real(c_double), intent(inout) :: c(*)
        integer(c_int), parameter :: b_panels_per_group = 4_c_int
        real(c_double), allocatable :: a_pack(:), b_group(:)
        integer(c_int) :: ii, kk, jj, i_len, k_len, n_len
        integer(c_int) :: i_rel, j_rel, i_tile, j_tile
        integer(c_int) :: j_group, j_panel_count, group_panel_count
        integer(c_int) :: panel_index, b_offset, pack_task, pack_task_count
        integer(c_int) :: p_rel, j_inner, src_base, dst_base

        j_panel_count = (n + nc - 1) / nc

        do kk = 1, k, kc
            k_len = min(kc, k - kk + 1)
            do j_group = 1, j_panel_count, b_panels_per_group
                group_panel_count = min(b_panels_per_group, j_panel_count - j_group + 1)
                allocate(b_group(k_len * group_panel_count * nc))
                pack_task_count = group_panel_count * k_len

                !$omp parallel private(a_pack, ii, jj, i_len, n_len, i_rel, j_rel, &
                !$omp& i_tile, j_tile, panel_index, b_offset, pack_task, p_rel, &
                !$omp& j_inner, src_base, dst_base)
                !$omp do schedule(static)
                do pack_task = 1, pack_task_count
                    panel_index = (pack_task - 1) / k_len
                    p_rel = mod(pack_task - 1, k_len) + 1
                    jj = 1 + (j_group + panel_index - 1) * nc
                    n_len = min(nc, n - jj + 1)
                    b_offset = 1 + panel_index * k_len * nc
                    src_base = (kk + p_rel - 2) * n + jj - 1
                    dst_base = b_offset + (p_rel - 1) * n_len - 1
                    !$omp simd
                    do j_inner = 1, n_len
                        b_group(dst_base + j_inner) = b(src_base + j_inner)
                    end do
                end do
                !$omp end do

                allocate(a_pack(mc * kc))
                !$omp do schedule(static)
                do ii = 1, m, mc
                    i_len = min(mc, m - ii + 1)
                    call pack_a_f64_4(m, k, ii, kk, i_len, k_len, a, a_pack)
                    do panel_index = 0, group_panel_count - 1
                        jj = 1 + (j_group + panel_index - 1) * nc
                        n_len = min(nc, n - jj + 1)
                        b_offset = 1 + panel_index * k_len * nc
                        do i_rel = 1, i_len, 4
                            i_tile = min(4_c_int, i_len - i_rel + 1)
                            do j_rel = 1, n_len, 8
                                j_tile = min(8_c_int, n_len - j_rel + 1)
                                if (i_tile == 4 .and. j_tile == 8) then
                                    call micro_f64_4x8(k_len, n, n_len, ii, jj, &
                                        i_rel, j_rel, a_pack, b_group(b_offset), c)
                                else
                                    call scalar_tile_f64_4(k_len, n, n_len, ii, jj, &
                                        i_rel, j_rel, i_tile, j_tile, a_pack, &
                                        b_group(b_offset), c)
                                end if
                            end do
                        end do
                    end do
                end do
                !$omp end do
                deallocate(a_pack)
                !$omp end parallel

                deallocate(b_group)
            end do
        end do
    end subroutine run_f64_4x8_bgroup4

    subroutine run_f64_4x8_dynamic(m, k, n, a, b, c, mc, kc, nc)
        integer(c_int), intent(in) :: m, k, n, mc, kc, nc
        real(c_double), intent(in) :: a(*), b(*)
        real(c_double), intent(inout) :: c(*)
        real(c_double), allocatable :: a_pack(:), b_slab(:)
        integer(c_int), allocatable :: b_offsets(:), b_j_starts(:), b_n_lens(:)
        integer(c_int) :: ii, kk, jj, i_len, k_len, n_len
        integer(c_int) :: i_rel, j_rel, i_tile, j_tile
        integer(c_int) :: j_panel, j_panel_count, b_offset, next_b_offset

        j_panel_count = (n + nc - 1) / nc

        do kk = 1, k, kc
            k_len = min(kc, k - kk + 1)
            allocate(b_slab(k_len * n))
            allocate(b_offsets(j_panel_count), b_j_starts(j_panel_count), &
                b_n_lens(j_panel_count))

            next_b_offset = 1
            do j_panel = 1, j_panel_count
                jj = 1 + (j_panel - 1) * nc
                n_len = min(nc, n - jj + 1)
                b_offsets(j_panel) = next_b_offset
                b_j_starts(j_panel) = jj
                b_n_lens(j_panel) = n_len
                next_b_offset = next_b_offset + k_len * n_len
            end do

            !$omp parallel private(a_pack, ii, jj, i_len, n_len, i_rel, j_rel, &
            !$omp& i_tile, j_tile, j_panel, b_offset)
            !$omp do schedule(dynamic)
            do j_panel = 1, j_panel_count
                jj = b_j_starts(j_panel)
                n_len = b_n_lens(j_panel)
                b_offset = b_offsets(j_panel)
                call pack_b_f64(k, n, kk, jj, k_len, n_len, b, b_slab(b_offset))
            end do
            !$omp end do

            allocate(a_pack(mc * kc))
            !$omp do schedule(dynamic)
            do ii = 1, m, mc
                i_len = min(mc, m - ii + 1)
                call pack_a_f64_4(m, k, ii, kk, i_len, k_len, a, a_pack)
                do j_panel = 1, j_panel_count
                    jj = b_j_starts(j_panel)
                    n_len = b_n_lens(j_panel)
                    b_offset = b_offsets(j_panel)
                    do i_rel = 1, i_len, 4
                        i_tile = min(4_c_int, i_len - i_rel + 1)
                        do j_rel = 1, n_len, 8
                            j_tile = min(8_c_int, n_len - j_rel + 1)
                            if (i_tile == 4 .and. j_tile == 8) then
                                call micro_f64_4x8(k_len, n, n_len, ii, jj, &
                                    i_rel, j_rel, a_pack, b_slab(b_offset), c)
                            else
                                call scalar_tile_f64_4(k_len, n, n_len, ii, jj, &
                                    i_rel, j_rel, i_tile, j_tile, a_pack, &
                                    b_slab(b_offset), c)
                            end if
                        end do
                    end do
                end do
            end do
            !$omp end do
            deallocate(a_pack)
            !$omp end parallel

            deallocate(b_slab, b_offsets, b_j_starts, b_n_lens)
        end do
    end subroutine run_f64_4x8_dynamic

    subroutine pack_a_f32(m, k, ii, kk, i_len, k_len, a, a_pack)
        integer(c_int), intent(in) :: m, k, ii, kk, i_len, k_len
        real(c_float), intent(in) :: a(*)
        real(c_float), intent(out) :: a_pack(*)
        integer(c_int) :: i_rel, p_rel, src_base, dst_base

        do i_rel = 1, i_len
            src_base = (ii + i_rel - 2) * k + kk - 1
            dst_base = (i_rel - 1) * k_len
            !$omp simd
            do p_rel = 1, k_len
                a_pack(dst_base + p_rel) = a(src_base + p_rel)
            end do
        end do
    end subroutine pack_a_f32

    subroutine pack_b_f32(k, n, kk, jj, k_len, n_len, b, b_pack)
        integer(c_int), intent(in) :: k, n, kk, jj, k_len, n_len
        real(c_float), intent(in) :: b(*)
        real(c_float), intent(out) :: b_pack(*)
        integer(c_int) :: p_rel, j_rel, src_base, dst_base

        do p_rel = 1, k_len
            src_base = (kk + p_rel - 2) * n + jj - 1
            dst_base = (p_rel - 1) * n_len
            !$omp simd
            do j_rel = 1, n_len
                b_pack(dst_base + j_rel) = b(src_base + j_rel)
            end do
        end do
    end subroutine pack_b_f32

    subroutine pack_a_f64(m, k, ii, kk, i_len, k_len, a, a_pack)
        integer(c_int), intent(in) :: m, k, ii, kk, i_len, k_len
        real(c_double), intent(in) :: a(*)
        real(c_double), intent(out) :: a_pack(*)
        integer(c_int) :: i_rel, p_rel, src_base, dst_base, panel_base, lane

        do i_rel = 1, i_len
            src_base = (ii + i_rel - 2) * k + kk - 1
            panel_base = ((i_rel - 1) / 8) * 8 * k_len
            lane = mod(i_rel - 1, 8)
            !$omp simd
            do p_rel = 1, k_len
                dst_base = panel_base + (p_rel - 1) * 8 + lane
                a_pack(dst_base + 1) = a(src_base + p_rel)
            end do
        end do
    end subroutine pack_a_f64

    subroutine pack_a_f64_4(m, k, ii, kk, i_len, k_len, a, a_pack)
        integer(c_int), intent(in) :: m, k, ii, kk, i_len, k_len
        real(c_double), intent(in) :: a(*)
        real(c_double), intent(out) :: a_pack(*)
        integer(c_int) :: i_rel, p_rel, src_base, dst_base, panel_base, lane

        do i_rel = 1, i_len
            src_base = (ii + i_rel - 2) * k + kk - 1
            panel_base = ((i_rel - 1) / 4) * 4 * k_len
            lane = mod(i_rel - 1, 4)
            !$omp simd
            do p_rel = 1, k_len
                dst_base = panel_base + (p_rel - 1) * 4 + lane
                a_pack(dst_base + 1) = a(src_base + p_rel)
            end do
        end do
    end subroutine pack_a_f64_4

    subroutine pack_b_f64(k, n, kk, jj, k_len, n_len, b, b_pack)
        integer(c_int), intent(in) :: k, n, kk, jj, k_len, n_len
        real(c_double), intent(in) :: b(*)
        real(c_double), intent(out) :: b_pack(*)
        integer(c_int) :: p_rel, j_rel, src_base, dst_base

        do p_rel = 1, k_len
            src_base = (kk + p_rel - 2) * n + jj - 1
            dst_base = (p_rel - 1) * n_len
            !$omp simd
            do j_rel = 1, n_len
                b_pack(dst_base + j_rel) = b(src_base + j_rel)
            end do
        end do
    end subroutine pack_b_f64

    subroutine micro_f32_8x8(k_len, n, n_len, ii, jj, i_rel, j_rel, a_pack, b_pack, c)
        integer(c_int), intent(in) :: k_len, n, n_len, ii, jj, i_rel, j_rel
        real(c_float), intent(in) :: a_pack(*), b_pack(*)
        real(c_float), intent(inout) :: c(*)
        integer(c_int) :: p_rel, a_base, b_base
        integer(c_int) :: c_base0, c_base1, c_base2, c_base3
        integer(c_int) :: c_base4, c_base5, c_base6, c_base7
        real(c_float) :: c0(8), c1(8), c2(8), c3(8), c4(8), c5(8), c6(8), c7(8)
        real(c_float) :: b_vec(8)
        real(c_float) :: a0, a1, a2, a3, a4, a5, a6, a7

        c_base0 = (ii + i_rel - 2) * n + jj + j_rel - 1
        c_base1 = (ii + i_rel - 1) * n + jj + j_rel - 1
        c_base2 = (ii + i_rel) * n + jj + j_rel - 1
        c_base3 = (ii + i_rel + 1) * n + jj + j_rel - 1
        c_base4 = (ii + i_rel + 2) * n + jj + j_rel - 1
        c_base5 = (ii + i_rel + 3) * n + jj + j_rel - 1
        c_base6 = (ii + i_rel + 4) * n + jj + j_rel - 1
        c_base7 = (ii + i_rel + 5) * n + jj + j_rel - 1
        c0 = c(c_base0:c_base0 + 7)
        c1 = c(c_base1:c_base1 + 7)
        c2 = c(c_base2:c_base2 + 7)
        c3 = c(c_base3:c_base3 + 7)
        c4 = c(c_base4:c_base4 + 7)
        c5 = c(c_base5:c_base5 + 7)
        c6 = c(c_base6:c_base6 + 7)
        c7 = c(c_base7:c_base7 + 7)

        ! Keep K scalar so contiguous j columns map to the eight FP32 AVX2 lanes.
        !DIR$ NOVECTOR
        do p_rel = 1, k_len
            a_base = (i_rel - 1) * k_len + p_rel
            b_base = (p_rel - 1) * n_len + j_rel
            a0 = a_pack(a_base)
            a1 = a_pack(a_base + k_len)
            a2 = a_pack(a_base + 2 * k_len)
            a3 = a_pack(a_base + 3 * k_len)
            a4 = a_pack(a_base + 4 * k_len)
            a5 = a_pack(a_base + 5 * k_len)
            a6 = a_pack(a_base + 6 * k_len)
            a7 = a_pack(a_base + 7 * k_len)
            b_vec = b_pack(b_base:b_base + 7)
            c0 = c0 + a0 * b_vec
            c1 = c1 + a1 * b_vec
            c2 = c2 + a2 * b_vec
            c3 = c3 + a3 * b_vec
            c4 = c4 + a4 * b_vec
            c5 = c5 + a5 * b_vec
            c6 = c6 + a6 * b_vec
            c7 = c7 + a7 * b_vec
        end do

        c(c_base0:c_base0 + 7) = c0
        c(c_base1:c_base1 + 7) = c1
        c(c_base2:c_base2 + 7) = c2
        c(c_base3:c_base3 + 7) = c3
        c(c_base4:c_base4 + 7) = c4
        c(c_base5:c_base5 + 7) = c5
        c(c_base6:c_base6 + 7) = c6
        c(c_base7:c_base7 + 7) = c7
    end subroutine micro_f32_8x8

    subroutine micro_f64_8x4(k_len, n, n_len, ii, jj, i_rel, j_rel, a_pack, b_pack, c)
        integer(c_int), intent(in) :: k_len, n, n_len, ii, jj, i_rel, j_rel
        real(c_double), intent(in) :: a_pack(*), b_pack(*)
        real(c_double), intent(inout) :: c(*)
        integer(c_int) :: p_rel, a_base, b_base
        integer(c_int) :: c_base0, c_base1, c_base2, c_base3
        integer(c_int) :: c_base4, c_base5, c_base6, c_base7
        real(c_double) :: c0(4), c1(4), c2(4), c3(4), c4(4), c5(4), c6(4), c7(4)
        real(c_double) :: b_vec(4)
        real(c_double) :: a0, a1, a2, a3, a4, a5, a6, a7

        c_base0 = (ii + i_rel - 2) * n + jj + j_rel - 1
        c_base1 = (ii + i_rel - 1) * n + jj + j_rel - 1
        c_base2 = (ii + i_rel) * n + jj + j_rel - 1
        c_base3 = (ii + i_rel + 1) * n + jj + j_rel - 1
        c_base4 = (ii + i_rel + 2) * n + jj + j_rel - 1
        c_base5 = (ii + i_rel + 3) * n + jj + j_rel - 1
        c_base6 = (ii + i_rel + 4) * n + jj + j_rel - 1
        c_base7 = (ii + i_rel + 5) * n + jj + j_rel - 1
        c0 = c(c_base0:c_base0 + 3)
        c1 = c(c_base1:c_base1 + 3)
        c2 = c(c_base2:c_base2 + 3)
        c3 = c(c_base3:c_base3 + 3)
        c4 = c(c_base4:c_base4 + 3)
        c5 = c(c_base5:c_base5 + 3)
        c6 = c(c_base6:c_base6 + 3)
        c7 = c(c_base7:c_base7 + 3)

        ! Keep K scalar so contiguous j columns map to the four FP64 AVX2 lanes.
        !DIR$ NOVECTOR
        do p_rel = 1, k_len
            a_base = ((i_rel - 1) / 8) * 8 * k_len + (p_rel - 1) * 8 + 1
            b_base = (p_rel - 1) * n_len + j_rel
            a0 = a_pack(a_base)
            a1 = a_pack(a_base + 1)
            a2 = a_pack(a_base + 2)
            a3 = a_pack(a_base + 3)
            a4 = a_pack(a_base + 4)
            a5 = a_pack(a_base + 5)
            a6 = a_pack(a_base + 6)
            a7 = a_pack(a_base + 7)
            b_vec = b_pack(b_base:b_base + 3)
            c0 = c0 + a0 * b_vec
            c1 = c1 + a1 * b_vec
            c2 = c2 + a2 * b_vec
            c3 = c3 + a3 * b_vec
            c4 = c4 + a4 * b_vec
            c5 = c5 + a5 * b_vec
            c6 = c6 + a6 * b_vec
            c7 = c7 + a7 * b_vec
        end do

        c(c_base0:c_base0 + 3) = c0
        c(c_base1:c_base1 + 3) = c1
        c(c_base2:c_base2 + 3) = c2
        c(c_base3:c_base3 + 3) = c3
        c(c_base4:c_base4 + 3) = c4
        c(c_base5:c_base5 + 3) = c5
        c(c_base6:c_base6 + 3) = c6
        c(c_base7:c_base7 + 3) = c7
    end subroutine micro_f64_8x4

    subroutine micro_f64_4x8_u1(k_len, n, n_len, ii, jj, i_rel, j_rel, a_pack, b_pack, c)
        integer(c_int), intent(in) :: k_len, n, n_len, ii, jj, i_rel, j_rel
        real(c_double), intent(in) :: a_pack(*), b_pack(*)
        real(c_double), intent(inout) :: c(*)
        integer(c_int) :: p_rel, a_base, b_base
        integer(c_int) :: c_base0, c_base1, c_base2, c_base3
        real(c_double) :: c0_lo(4), c0_hi(4), c1_lo(4), c1_hi(4)
        real(c_double) :: c2_lo(4), c2_hi(4), c3_lo(4), c3_hi(4)
        real(c_double) :: b_lo(4), b_hi(4)
        real(c_double) :: a0, a1, a2, a3

        c_base0 = (ii + i_rel - 2) * n + jj + j_rel - 1
        c_base1 = (ii + i_rel - 1) * n + jj + j_rel - 1
        c_base2 = (ii + i_rel) * n + jj + j_rel - 1
        c_base3 = (ii + i_rel + 1) * n + jj + j_rel - 1
        c0_lo = c(c_base0:c_base0 + 3)
        c0_hi = c(c_base0 + 4:c_base0 + 7)
        c1_lo = c(c_base1:c_base1 + 3)
        c1_hi = c(c_base1 + 4:c_base1 + 7)
        c2_lo = c(c_base2:c_base2 + 3)
        c2_hi = c(c_base2 + 4:c_base2 + 7)
        c3_lo = c(c_base3:c_base3 + 3)
        c3_hi = c(c_base3 + 4:c_base3 + 7)

        ! Keep K scalar so two contiguous FP64 vectors cover eight output columns.
        !DIR$ NOVECTOR
        do p_rel = 1, k_len
            a_base = ((i_rel - 1) / 4) * 4 * k_len + (p_rel - 1) * 4 + 1
            b_base = (p_rel - 1) * n_len + j_rel
            a0 = a_pack(a_base)
            a1 = a_pack(a_base + 1)
            a2 = a_pack(a_base + 2)
            a3 = a_pack(a_base + 3)
            b_lo = b_pack(b_base:b_base + 3)
            b_hi = b_pack(b_base + 4:b_base + 7)
            c0_lo = c0_lo + a0 * b_lo
            c0_hi = c0_hi + a0 * b_hi
            c1_lo = c1_lo + a1 * b_lo
            c1_hi = c1_hi + a1 * b_hi
            c2_lo = c2_lo + a2 * b_lo
            c2_hi = c2_hi + a2 * b_hi
            c3_lo = c3_lo + a3 * b_lo
            c3_hi = c3_hi + a3 * b_hi
        end do

        c(c_base0:c_base0 + 3) = c0_lo
        c(c_base0 + 4:c_base0 + 7) = c0_hi
        c(c_base1:c_base1 + 3) = c1_lo
        c(c_base1 + 4:c_base1 + 7) = c1_hi
        c(c_base2:c_base2 + 3) = c2_lo
        c(c_base2 + 4:c_base2 + 7) = c2_hi
        c(c_base3:c_base3 + 3) = c3_lo
        c(c_base3 + 4:c_base3 + 7) = c3_hi
    end subroutine micro_f64_4x8_u1

    subroutine micro_f64_4x8(k_len, n, n_len, ii, jj, i_rel, j_rel, a_pack, b_pack, c)
        integer(c_int), intent(in) :: k_len, n, n_len, ii, jj, i_rel, j_rel
        real(c_double), intent(in) :: a_pack(*), b_pack(*)
        real(c_double), intent(inout) :: c(*)
        integer(c_int) :: p_rel, a_base, b_base, p_limit
        integer(c_int) :: c_base0, c_base1, c_base2, c_base3
        real(c_double) :: c0_lo(4), c0_hi(4), c1_lo(4), c1_hi(4)
        real(c_double) :: c2_lo(4), c2_hi(4), c3_lo(4), c3_hi(4)
        real(c_double) :: b_lo(4), b_hi(4)
        real(c_double) :: a0, a1, a2, a3

        c_base0 = (ii + i_rel - 2) * n + jj + j_rel - 1
        c_base1 = (ii + i_rel - 1) * n + jj + j_rel - 1
        c_base2 = (ii + i_rel) * n + jj + j_rel - 1
        c_base3 = (ii + i_rel + 1) * n + jj + j_rel - 1
        c0_lo = c(c_base0:c_base0 + 3)
        c0_hi = c(c_base0 + 4:c_base0 + 7)
        c1_lo = c(c_base1:c_base1 + 3)
        c1_hi = c(c_base1 + 4:c_base1 + 7)
        c2_lo = c(c_base2:c_base2 + 3)
        c2_hi = c(c_base2 + 4:c_base2 + 7)
        c3_lo = c(c_base3:c_base3 + 3)
        c3_hi = c(c_base3 + 4:c_base3 + 7)

        p_limit = k_len - mod(k_len, 2_c_int)
        ! Keep K scalar so two contiguous FP64 vectors cover eight output columns.
        !DIR$ NOVECTOR
        do p_rel = 1, p_limit, 2
            a_base = ((i_rel - 1) / 4) * 4 * k_len + (p_rel - 1) * 4 + 1
            b_base = (p_rel - 1) * n_len + j_rel
            a0 = a_pack(a_base)
            a1 = a_pack(a_base + 1)
            a2 = a_pack(a_base + 2)
            a3 = a_pack(a_base + 3)
            b_lo = b_pack(b_base:b_base + 3)
            b_hi = b_pack(b_base + 4:b_base + 7)
            c0_lo = c0_lo + a0 * b_lo
            c0_hi = c0_hi + a0 * b_hi
            c1_lo = c1_lo + a1 * b_lo
            c1_hi = c1_hi + a1 * b_hi
            c2_lo = c2_lo + a2 * b_lo
            c2_hi = c2_hi + a2 * b_hi
            c3_lo = c3_lo + a3 * b_lo
            c3_hi = c3_hi + a3 * b_hi

            a_base = a_base + 4
            b_base = b_base + n_len
            a0 = a_pack(a_base)
            a1 = a_pack(a_base + 1)
            a2 = a_pack(a_base + 2)
            a3 = a_pack(a_base + 3)
            b_lo = b_pack(b_base:b_base + 3)
            b_hi = b_pack(b_base + 4:b_base + 7)
            c0_lo = c0_lo + a0 * b_lo
            c0_hi = c0_hi + a0 * b_hi
            c1_lo = c1_lo + a1 * b_lo
            c1_hi = c1_hi + a1 * b_hi
            c2_lo = c2_lo + a2 * b_lo
            c2_hi = c2_hi + a2 * b_hi
            c3_lo = c3_lo + a3 * b_lo
            c3_hi = c3_hi + a3 * b_hi
        end do

        !DIR$ NOVECTOR
        do p_rel = p_limit + 1, k_len
            a_base = ((i_rel - 1) / 4) * 4 * k_len + (p_rel - 1) * 4 + 1
            b_base = (p_rel - 1) * n_len + j_rel
            a0 = a_pack(a_base)
            a1 = a_pack(a_base + 1)
            a2 = a_pack(a_base + 2)
            a3 = a_pack(a_base + 3)
            b_lo = b_pack(b_base:b_base + 3)
            b_hi = b_pack(b_base + 4:b_base + 7)
            c0_lo = c0_lo + a0 * b_lo
            c0_hi = c0_hi + a0 * b_hi
            c1_lo = c1_lo + a1 * b_lo
            c1_hi = c1_hi + a1 * b_hi
            c2_lo = c2_lo + a2 * b_lo
            c2_hi = c2_hi + a2 * b_hi
            c3_lo = c3_lo + a3 * b_lo
            c3_hi = c3_hi + a3 * b_hi
        end do

        c(c_base0:c_base0 + 3) = c0_lo
        c(c_base0 + 4:c_base0 + 7) = c0_hi
        c(c_base1:c_base1 + 3) = c1_lo
        c(c_base1 + 4:c_base1 + 7) = c1_hi
        c(c_base2:c_base2 + 3) = c2_lo
        c(c_base2 + 4:c_base2 + 7) = c2_hi
        c(c_base3:c_base3 + 3) = c3_lo
        c(c_base3 + 4:c_base3 + 7) = c3_hi
    end subroutine micro_f64_4x8

    subroutine scalar_tile_f32(k_len, n, n_len, ii, jj, i_rel, j_rel, i_tile, j_tile, a_pack, b_pack, c)
        integer(c_int), intent(in) :: k_len, n, n_len, ii, jj, i_rel, j_rel, i_tile, j_tile
        real(c_float), intent(in) :: a_pack(*), b_pack(*)
        real(c_float), intent(inout) :: c(*)
        integer(c_int) :: i_inner, j_inner, p_rel, c_index
        real(c_float) :: sum_value

        do i_inner = 0, i_tile - 1
            do j_inner = 0, j_tile - 1
                c_index = (ii + i_rel + i_inner - 2) * n + jj + j_rel + j_inner - 1
                sum_value = c(c_index)
                do p_rel = 1, k_len
                    sum_value = sum_value + a_pack((i_rel + i_inner - 1) * k_len + p_rel) * &
                        b_pack((p_rel - 1) * n_len + j_rel + j_inner)
                end do
                c(c_index) = sum_value
            end do
        end do
    end subroutine scalar_tile_f32

    subroutine scalar_tile_f64(k_len, n, n_len, ii, jj, i_rel, j_rel, i_tile, j_tile, a_pack, b_pack, c)
        integer(c_int), intent(in) :: k_len, n, n_len, ii, jj, i_rel, j_rel, i_tile, j_tile
        real(c_double), intent(in) :: a_pack(*), b_pack(*)
        real(c_double), intent(inout) :: c(*)
        integer(c_int) :: i_inner, j_inner, p_rel, c_index, a_index, row_rel
        real(c_double) :: sum_value

        do i_inner = 0, i_tile - 1
            do j_inner = 0, j_tile - 1
                c_index = (ii + i_rel + i_inner - 2) * n + jj + j_rel + j_inner - 1
                sum_value = c(c_index)
                row_rel = i_rel + i_inner
                do p_rel = 1, k_len
                    a_index = ((row_rel - 1) / 8) * 8 * k_len + &
                        (p_rel - 1) * 8 + mod(row_rel - 1, 8) + 1
                    sum_value = sum_value + a_pack(a_index) * &
                        b_pack((p_rel - 1) * n_len + j_rel + j_inner)
                end do
                c(c_index) = sum_value
            end do
        end do
    end subroutine scalar_tile_f64

    subroutine scalar_tile_f64_4(k_len, n, n_len, ii, jj, i_rel, j_rel, i_tile, j_tile, a_pack, b_pack, c)
        integer(c_int), intent(in) :: k_len, n, n_len, ii, jj, i_rel, j_rel, i_tile, j_tile
        real(c_double), intent(in) :: a_pack(*), b_pack(*)
        real(c_double), intent(inout) :: c(*)
        integer(c_int) :: i_inner, j_inner, p_rel, c_index, a_index, row_rel
        real(c_double) :: sum_value

        do i_inner = 0, i_tile - 1
            do j_inner = 0, j_tile - 1
                c_index = (ii + i_rel + i_inner - 2) * n + jj + j_rel + j_inner - 1
                sum_value = c(c_index)
                row_rel = i_rel + i_inner
                do p_rel = 1, k_len
                    a_index = ((row_rel - 1) / 4) * 4 * k_len + &
                        (p_rel - 1) * 4 + mod(row_rel - 1, 4) + 1
                    sum_value = sum_value + a_pack(a_index) * &
                        b_pack((p_rel - 1) * n_len + j_rel + j_inner)
                end do
                c(c_index) = sum_value
            end do
        end do
    end subroutine scalar_tile_f64_4
end module gemm_experimental_wrappers
