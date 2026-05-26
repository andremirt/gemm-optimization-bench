module gemm_naive_wrappers
    use, intrinsic :: iso_c_binding, only: c_float, c_double, c_int
    implicit none
contains
    subroutine gemm_naive_f32(m, k, n, a, b, c) bind(C, name="gemm_naive_f32")
        integer(c_int), value, intent(in) :: m
        integer(c_int), value, intent(in) :: k
        integer(c_int), value, intent(in) :: n
        real(c_float), intent(in) :: a(*)
        real(c_float), intent(in) :: b(*)
        real(c_float), intent(inout) :: c(*)
        integer(c_int) :: i
        integer(c_int) :: j
        integer(c_int) :: p
        integer(c_int) :: a_row_offset
        integer(c_int) :: b_row_offset
        integer(c_int) :: c_row_offset
        real(c_float) :: a_ip

        !$omp parallel do schedule(static) private(a_row_offset, b_row_offset, c_row_offset, p, j, a_ip)
        do i = 1, m
            a_row_offset = (i - 1) * k
            c_row_offset = (i - 1) * n
            do p = 1, k
                a_ip = a(a_row_offset + p)
                b_row_offset = (p - 1) * n
                !$omp simd
                do j = 1, n
                    c(c_row_offset + j) = c(c_row_offset + j) + &
                        a_ip * b(b_row_offset + j)
                end do
            end do
        end do
        !$omp end parallel do
    end subroutine gemm_naive_f32

    subroutine gemm_naive_f64(m, k, n, a, b, c) bind(C, name="gemm_naive_f64")
        integer(c_int), value, intent(in) :: m
        integer(c_int), value, intent(in) :: k
        integer(c_int), value, intent(in) :: n
        real(c_double), intent(in) :: a(*)
        real(c_double), intent(in) :: b(*)
        real(c_double), intent(inout) :: c(*)
        integer(c_int) :: i
        integer(c_int) :: j
        integer(c_int) :: p
        integer(c_int) :: a_row_offset
        integer(c_int) :: b_row_offset
        integer(c_int) :: c_row_offset
        real(c_double) :: a_ip

        !$omp parallel do schedule(static) private(a_row_offset, b_row_offset, c_row_offset, p, j, a_ip)
        do i = 1, m
            a_row_offset = (i - 1) * k
            c_row_offset = (i - 1) * n
            do p = 1, k
                a_ip = a(a_row_offset + p)
                b_row_offset = (p - 1) * n
                !$omp simd
                do j = 1, n
                    c(c_row_offset + j) = c(c_row_offset + j) + &
                        a_ip * b(b_row_offset + j)
                end do
            end do
        end do
        !$omp end parallel do
    end subroutine gemm_naive_f64
end module gemm_naive_wrappers
