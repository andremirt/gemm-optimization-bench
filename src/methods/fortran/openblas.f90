module gemm_openblas_wrappers
    use, intrinsic :: iso_c_binding, only: c_float, c_double, c_int
    implicit none

    interface
        subroutine sgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
            import :: c_float, c_int
            character(len=1), intent(in) :: transa
            character(len=1), intent(in) :: transb
            integer(c_int), intent(in) :: m
            integer(c_int), intent(in) :: n
            integer(c_int), intent(in) :: k
            real(c_float), intent(in) :: alpha
            real(c_float), intent(in) :: a(*)
            integer(c_int), intent(in) :: lda
            real(c_float), intent(in) :: b(*)
            integer(c_int), intent(in) :: ldb
            real(c_float), intent(in) :: beta
            real(c_float), intent(inout) :: c(*)
            integer(c_int), intent(in) :: ldc
        end subroutine sgemm

        subroutine dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
            import :: c_double, c_int
            character(len=1), intent(in) :: transa
            character(len=1), intent(in) :: transb
            integer(c_int), intent(in) :: m
            integer(c_int), intent(in) :: n
            integer(c_int), intent(in) :: k
            real(c_double), intent(in) :: alpha
            real(c_double), intent(in) :: a(*)
            integer(c_int), intent(in) :: lda
            real(c_double), intent(in) :: b(*)
            integer(c_int), intent(in) :: ldb
            real(c_double), intent(in) :: beta
            real(c_double), intent(inout) :: c(*)
            integer(c_int), intent(in) :: ldc
        end subroutine dgemm
    end interface
contains
    subroutine gemm_openblas_f32(m, k, n, a, b, c) bind(C, name="gemm_openblas_f32")
        integer(c_int), value, intent(in) :: m
        integer(c_int), value, intent(in) :: k
        integer(c_int), value, intent(in) :: n
        real(c_float), intent(in) :: a(*)
        real(c_float), intent(in) :: b(*)
        real(c_float), intent(inout) :: c(*)
        real(c_float), parameter :: alpha = 1.0_c_float
        real(c_float), parameter :: beta = 0.0_c_float

        call sgemm("N", "N", n, m, k, alpha, b, n, a, k, beta, c, n)
    end subroutine gemm_openblas_f32

    subroutine gemm_openblas_f64(m, k, n, a, b, c) bind(C, name="gemm_openblas_f64")
        integer(c_int), value, intent(in) :: m
        integer(c_int), value, intent(in) :: k
        integer(c_int), value, intent(in) :: n
        real(c_double), intent(in) :: a(*)
        real(c_double), intent(in) :: b(*)
        real(c_double), intent(inout) :: c(*)
        real(c_double), parameter :: alpha = 1.0_c_double
        real(c_double), parameter :: beta = 0.0_c_double

        call dgemm("N", "N", n, m, k, alpha, b, n, a, k, beta, c, n)
    end subroutine gemm_openblas_f64
end module gemm_openblas_wrappers
