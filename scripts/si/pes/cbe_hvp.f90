! Curvature product of the CBE surface.
!
! The analytic gradient is the NDER=1 derivative. Its directional derivative
! is the forward-mode dual of that gradient along v. The dual part of the
! Cartesian gradient is H v. No step is taken, and no Hessian is stored.
subroutine cbe_hvp_init() bind(c, name="cbe_hvp_init")
  implicit none
  call zprepot()
end subroutine

subroutine cbe_hvp(n, x, v, hv, ops, scale) bind(c, name="cbe_hvp")
  use iso_c_binding
  use dual_mod
  implicit none
  integer(c_int), value :: n
  real(c_double), intent(in) :: x(18, n), v(18, n)
  real(c_double), intent(out) :: hv(18, n)
  integer(c_int64_t), intent(out) :: ops
  real(c_double), intent(out) :: scale
  integer, parameter :: natom = 25, isurf = 5, jsurf = 15
  type(dual) :: pengygs, pengyes(isurf), pengyij(jsurf)
  type(dual) :: dgscart(natom, 3), descart(natom, 3, isurf), dijcart(natom, 3, jsurf)
  common /zusrocm/ pengygs, pengyes, pengyij, dgscart, descart, dijcart
  type(dual) :: cart(6, 3), en
  integer :: j, a, c, k
  call dual_reset()
  scale = 0d0
  do j = 1, n
    do a = 1, 6
      do c = 1, 3
        k = (a - 1) * 3 + c
        cart(a, c) = dual(x(k, j), v(k, j), 0d0, 0d0)
      end do
    end do
    call zch4hpot_inter(cart, en)
    do a = 1, 6
      do c = 1, 3
        k = (a - 1) * 3 + c
        hv(k, j) = dgscart(a, c)%d1
        scale = max(scale, abs(hv(k, j)), abs(dgscart(a, c)%re))
      end do
    end do
  end do
  ops = dual_operations()
end subroutine

subroutine cbe_jet(n, x, v, hv, cubic, quartic, ops, scale) bind(c, name="cbe_jet")
  use iso_c_binding
  use dual_mod
  implicit none
  integer(c_int), value :: n
  real(c_double), intent(in) :: x(18, n), v(18, n)
  real(c_double), intent(out) :: hv(18, n), cubic(18, n), quartic(18, n)
  integer(c_int64_t), intent(out) :: ops
  real(c_double), intent(out) :: scale
  integer, parameter :: natom = 25, isurf = 5, jsurf = 15
  type(dual) :: pengygs, pengyes(isurf), pengyij(jsurf)
  type(dual) :: dgscart(natom, 3), descart(natom, 3, isurf), dijcart(natom, 3, jsurf)
  common /zusrocm/ pengygs, pengyes, pengyij, dgscart, descart, dijcart
  type(dual) :: cart(6, 3), en
  integer :: j, a, c, k
  call dual_reset()
  scale = 0d0
  do j = 1, n
    do a = 1, 6
      do c = 1, 3
        k = (a - 1) * 3 + c
        cart(a, c) = dual(x(k, j), v(k, j), 0d0, 0d0)
      end do
    end do
    call zch4hpot_inter(cart, en)
    do a = 1, 6
      do c = 1, 3
        k = (a - 1) * 3 + c
        hv(k, j) = dgscart(a, c)%d1
        cubic(k, j) = dgscart(a, c)%d2
        quartic(k, j) = dgscart(a, c)%d3
        scale = max(scale, abs(hv(k, j)), abs(cubic(k, j)), abs(quartic(k, j)), abs(dgscart(a, c)%re))
      end do
    end do
  end do
  ops = dual_operations()
end subroutine
