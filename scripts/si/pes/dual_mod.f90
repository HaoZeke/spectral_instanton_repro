! Forward-mode jet through third derivative.
!
! A value carries the function and its first three derivatives with respect
! to one parameter. Arithmetic is the product rule, so the derivatives are
! exact: there is no step. d1 of a gradient is H v, d2 is D³V(v, v) and d3
! is D⁴V(v, v, v).
module dual_mod
  use iso_c_binding, only: c_int64_t, c_double
  implicit none
  integer(c_int64_t), save :: dual_ops = 0_c_int64_t
  type :: dual
    sequence
    real(c_double) :: re
    real(c_double) :: d1
    real(c_double) :: d2
    real(c_double) :: d3
  end type
  interface operator(*)
    module procedure mul_dd, mul_dr, mul_rd, mul_d4, mul_4d
  end interface
  interface operator(/)
    module procedure div_dd, div_dr, div_rd, div_d4, div_4d
  end interface
  interface operator(+)
    module procedure add_dd, add_dr, add_rd, add_d4, add_4d
  end interface
  interface operator(-)
    module procedure sub_dd, sub_dr, sub_rd, sub_d4, sub_4d, neg_d
  end interface
  interface operator(**)
    module procedure pow_di
  end interface
  interface assignment(=)
    module procedure assign_real, assign_int
  end interface
  interface real
    module procedure dual_real
  end interface
  interface sqrt
    module procedure dual_sqrt
  end interface
  interface exp
    module procedure dual_exp
  end interface
  interface abs
    module procedure dual_abs
  end interface
  interface cos
    module procedure dual_cos
  end interface
  interface sin
    module procedure dual_sin
  end interface
  interface tan
    module procedure dual_tan
  end interface
  interface tanh
    module procedure dual_tanh
  end interface
  interface cosh
    module procedure dual_cosh
  end interface
  interface acos
    module procedure dual_acos
  end interface
  interface atan
    module procedure dual_atan
  end interface
  interface max
    module procedure dual_max
  end interface
contains
  subroutine dual_reset()
    dual_ops = 0_c_int64_t
  end subroutine

  integer(c_int64_t) function dual_operations()
    dual_operations = dual_ops
  end function

  impure elemental subroutine tally()
    dual_ops = dual_ops + 1_c_int64_t
  end subroutine

  impure elemental subroutine zero_deriv(c)
    type(dual), intent(inout) :: c
    c%d1 = 0d0
    c%d2 = 0d0
    c%d3 = 0d0
  end subroutine

  impure elemental function add_dd(a, b) result(c)
    type(dual), intent(in) :: a, b
    type(dual) :: c
    call tally()
    c%re = a%re + b%re
    c%d1 = a%d1 + b%d1
    c%d2 = a%d2 + b%d2
    c%d3 = a%d3 + b%d3
  end function

  impure elemental function add_dr(a, b) result(c)
    type(dual), intent(in) :: a
    real(c_double), intent(in) :: b
    type(dual) :: c
    call tally()
    c%re = a%re + b
    c%d1 = a%d1
    c%d2 = a%d2
    c%d3 = a%d3
  end function

  impure elemental function add_rd(a, b) result(c)
    real(c_double), intent(in) :: a
    type(dual), intent(in) :: b
    type(dual) :: c
    call tally()
    c%re = a + b%re
    c%d1 = b%d1
    c%d2 = b%d2
    c%d3 = b%d3
  end function

  impure elemental function add_d4(a, b) result(c)
    type(dual), intent(in) :: a
    real, intent(in) :: b
    type(dual) :: c
    call tally()
    c%re = a%re + b
    c%d1 = a%d1
    c%d2 = a%d2
    c%d3 = a%d3
  end function

  impure elemental function add_4d(a, b) result(c)
    real, intent(in) :: a
    type(dual), intent(in) :: b
    type(dual) :: c
    call tally()
    c%re = a + b%re
    c%d1 = b%d1
    c%d2 = b%d2
    c%d3 = b%d3
  end function

  impure elemental function sub_dd(a, b) result(c)
    type(dual), intent(in) :: a, b
    type(dual) :: c
    call tally()
    c%re = a%re - b%re
    c%d1 = a%d1 - b%d1
    c%d2 = a%d2 - b%d2
    c%d3 = a%d3 - b%d3
  end function

  impure elemental function sub_dr(a, b) result(c)
    type(dual), intent(in) :: a
    real(c_double), intent(in) :: b
    type(dual) :: c
    call tally()
    c%re = a%re - b
    c%d1 = a%d1
    c%d2 = a%d2
    c%d3 = a%d3
  end function

  impure elemental function sub_rd(a, b) result(c)
    real(c_double), intent(in) :: a
    type(dual), intent(in) :: b
    type(dual) :: c
    call tally()
    c%re = a - b%re
    c%d1 = -b%d1
    c%d2 = -b%d2
    c%d3 = -b%d3
  end function

  impure elemental function sub_d4(a, b) result(c)
    type(dual), intent(in) :: a
    real, intent(in) :: b
    type(dual) :: c
    call tally()
    c%re = a%re - b
    c%d1 = a%d1
    c%d2 = a%d2
    c%d3 = a%d3
  end function

  impure elemental function sub_4d(a, b) result(c)
    real, intent(in) :: a
    type(dual), intent(in) :: b
    type(dual) :: c
    call tally()
    c%re = a - b%re
    c%d1 = -b%d1
    c%d2 = -b%d2
    c%d3 = -b%d3
  end function

  impure elemental function neg_d(a) result(c)
    type(dual), intent(in) :: a
    type(dual) :: c
    call tally()
    c%re = -a%re
    c%d1 = -a%d1
    c%d2 = -a%d2
    c%d3 = -a%d3
  end function

  impure elemental function mul_dd(a, b) result(c)
    type(dual), intent(in) :: a, b
    type(dual) :: c
    call tally()
    c%re = a%re * b%re
    c%d1 = a%re * b%d1 + a%d1 * b%re
    c%d2 = a%d2 * b%re + 2d0 * a%d1 * b%d1 + a%re * b%d2
    c%d3 = a%d3 * b%re + 3d0 * a%d2 * b%d1 + 3d0 * a%d1 * b%d2 + a%re * b%d3
  end function

  impure elemental function mul_dr(a, b) result(c)
    type(dual), intent(in) :: a
    real(c_double), intent(in) :: b
    type(dual) :: c
    call tally()
    c%re = a%re * b
    c%d1 = a%d1 * b
    c%d2 = a%d2 * b
    c%d3 = a%d3 * b
  end function

  impure elemental function mul_rd(a, b) result(c)
    real(c_double), intent(in) :: a
    type(dual), intent(in) :: b
    type(dual) :: c
    call tally()
    c%re = a * b%re
    c%d1 = a * b%d1
    c%d2 = a * b%d2
    c%d3 = a * b%d3
  end function

  impure elemental function mul_d4(a, b) result(c)
    type(dual), intent(in) :: a
    real, intent(in) :: b
    type(dual) :: c
    call tally()
    c%re = a%re * b
    c%d1 = a%d1 * b
    c%d2 = a%d2 * b
    c%d3 = a%d3 * b
  end function

  impure elemental function mul_4d(a, b) result(c)
    real, intent(in) :: a
    type(dual), intent(in) :: b
    type(dual) :: c
    call tally()
    c%re = a * b%re
    c%d1 = a * b%d1
    c%d2 = a * b%d2
    c%d3 = a * b%d3
  end function

  impure elemental function div_dd(a, b) result(c)
    type(dual), intent(in) :: a, b
    type(dual) :: c
    type(dual) :: inv
    call tally()
    inv = reciprocal(b)
    c%re = a%re / b%re
    c%d1 = (a%d1 * b%re - a%re * b%d1) / (b%re * b%re)
    c%d2 = a%d2 * inv%re + 2d0 * a%d1 * inv%d1 + a%re * inv%d2
    c%d3 = a%d3 * inv%re + 3d0 * a%d2 * inv%d1 + 3d0 * a%d1 * inv%d2 + a%re * inv%d3
  end function

  impure elemental function div_dr(a, b) result(c)
    type(dual), intent(in) :: a
    real(c_double), intent(in) :: b
    type(dual) :: c
    call tally()
    c%re = a%re / b
    c%d1 = a%d1 / b
    c%d2 = a%d2 / b
    c%d3 = a%d3 / b
  end function

  impure elemental function div_rd(a, b) result(c)
    real(c_double), intent(in) :: a
    type(dual), intent(in) :: b
    type(dual) :: c, inv
    call tally()
    inv = reciprocal(b)
    c%re = a / b%re
    c%d1 = -a * b%d1 / (b%re * b%re)
    c%d2 = a * inv%d2
    c%d3 = a * inv%d3
  end function

  impure elemental function div_d4(a, b) result(c)
    type(dual), intent(in) :: a
    real, intent(in) :: b
    type(dual) :: c
    call tally()
    c%re = a%re / b
    c%d1 = a%d1 / b
    c%d2 = a%d2 / b
    c%d3 = a%d3 / b
  end function

  impure elemental function div_4d(a, b) result(c)
    real, intent(in) :: a
    type(dual), intent(in) :: b
    type(dual) :: c, inv
    call tally()
    inv = reciprocal(b)
    c%re = a / b%re
    c%d1 = -a * b%d1 / (b%re * b%re)
    c%d2 = a * inv%d2
    c%d3 = a * inv%d3
  end function

  impure elemental function reciprocal(a) result(c)
    type(dual), intent(in) :: a
    type(dual) :: c
    real(c_double) :: inv, inv2, inv3, inv4
    inv = 1d0 / a%re
    inv2 = inv * inv
    inv3 = inv2 * inv
    inv4 = inv2 * inv2
    c%re = inv
    c%d1 = -a%d1 * inv2
    c%d2 = -a%d2 * inv2 + 2d0 * a%d1 * a%d1 * inv3
    c%d3 = -a%d3 * inv2 + 6d0 * a%d1 * a%d2 * inv3 - 6d0 * a%d1 * a%d1 * a%d1 * inv4
  end function

  impure elemental function pow_di(a, n) result(c)
    type(dual), intent(in) :: a
    integer, intent(in) :: n
    type(dual) :: c
    real(c_double) :: base, p2, p3
    if (n == 0) then
      c%re = 1d0
      c%d1 = 0d0
      c%d2 = 0d0
      c%d3 = 0d0
      return
    end if
    if (n == 1) then
      c = a
      return
    end if
    if (n == 2) then
      c = a * a
      return
    end if
    call tally()
    base = a%re ** (n - 1)
    c%re = a%re * base
    c%d1 = real(n, c_double) * base * a%d1
    p2 = real(n * (n - 1), c_double) * a%re ** (n - 2)
    p3 = real(n * (n - 1) * (n - 2), c_double) * a%re ** (n - 3)
    c%d2 = p2 * a%d1 * a%d1 + real(n, c_double) * base * a%d2
    c%d3 = p3 * a%d1 * a%d1 * a%d1 + 3d0 * p2 * a%d1 * a%d2 &
      + real(n, c_double) * base * a%d3
  end function

  subroutine dual_zero_powers_probe(out) bind(C, name="dual_zero_powers_probe")
    real(c_double), intent(out) :: out(12)
    type(dual) :: a, c
    a%re = 0d0
    a%d1 = 1d0
    a%d2 = 5d0
    a%d3 = 7d0
    c = a ** 0
    out(1:4) = [c%re, c%d1, c%d2, c%d3]
    c = a ** 1
    out(5:8) = [c%re, c%d1, c%d2, c%d3]
    c = a ** 2
    out(9:12) = [c%re, c%d1, c%d2, c%d3]
  end subroutine

  impure elemental subroutine assign_real(a, b)
    type(dual), intent(out) :: a
    real(c_double), intent(in) :: b
    call tally()
    a%re = b
    a%d1 = 0d0
    a%d2 = 0d0
    a%d3 = 0d0
  end subroutine

  impure elemental subroutine assign_int(a, b)
    type(dual), intent(out) :: a
    integer, intent(in) :: b
    call tally()
    a%re = real(b, c_double)
    a%d1 = 0d0
    a%d2 = 0d0
    a%d3 = 0d0
  end subroutine

  impure elemental function dual_real(a) result(c)
    type(dual), intent(in) :: a
    real(c_double) :: c
    c = a%re
  end function

  impure elemental function dual_sqrt(a) result(c)
    type(dual), intent(in) :: a
    type(dual) :: c
    real(c_double) :: s, inv
    call tally()
    s = sqrt(a%re)
    inv = 1d0 / s
    c%re = s
    c%d1 = a%d1 / (2d0 * c%re)
    c%d2 = 0.5d0 * a%d2 * inv - c%d1 * c%d1 * inv
    c%d3 = 0.5d0 * a%d3 * inv - 0.5d0 * a%d2 * c%d1 * inv * inv &
      - 2d0 * c%d1 * c%d2 * inv + c%d1 * c%d1 * c%d1 * inv * inv
  end function

  impure elemental function dual_exp(a) result(c)
    type(dual), intent(in) :: a
    type(dual) :: c
    call tally()
    c%re = exp(a%re)
    c%d1 = c%re * a%d1
    c%d2 = c%re * (a%d1 * a%d1 + a%d2)
    c%d3 = c%re * (a%d1 * (a%d1 * a%d1 + a%d2) + 2d0 * a%d1 * a%d2 + a%d3)
  end function

  impure elemental function dual_abs(a) result(c)
    type(dual), intent(in) :: a
    type(dual) :: c
    real(c_double) :: s
    call tally()
    s = sign(1d0, a%re)
    c%re = abs(a%re)
    c%d1 = s * a%d1
    c%d2 = s * a%d2
    c%d3 = s * a%d3
  end function

  impure elemental function dual_sin(a) result(c)
    type(dual), intent(in) :: a
    type(dual) :: c
    real(c_double) :: s, co
    call tally()
    s = sin(a%re)
    co = cos(a%re)
    c%re = s
    c%d1 = co * a%d1
    c%d2 = co * a%d2 - s * a%d1 * a%d1
    c%d3 = co * a%d3 - co * a%d1 * a%d1 * a%d1 - 3d0 * s * a%d1 * a%d2
  end function

  impure elemental function dual_cos(a) result(c)
    type(dual), intent(in) :: a
    type(dual) :: c
    real(c_double) :: s, co
    call tally()
    s = sin(a%re)
    co = cos(a%re)
    c%re = co
    c%d1 = -s * a%d1
    c%d2 = -co * a%d1 * a%d1 - s * a%d2
    c%d3 = -s * a%d3 - 3d0 * co * a%d1 * a%d2 + s * a%d1 * a%d1 * a%d1
  end function

  impure elemental function dual_tan(a) result(c)
    type(dual), intent(in) :: a
    type(dual) :: c
    real(c_double) :: co, sec2, t
    call tally()
    t = tan(a%re)
    co = cos(a%re)
    sec2 = 1d0 / (co * co)
    c%re = t
    c%d1 = a%d1 / (co * co)
    c%d2 = sec2 * a%d2 + 2d0 * t * sec2 * a%d1 * a%d1
    c%d3 = sec2 * a%d3 + 6d0 * t * sec2 * a%d1 * a%d2 + (2d0 * sec2 * sec2 + 4d0 * t * t * sec2) * a%d1 * a%d1 * a%d1
  end function

  impure elemental function dual_tanh(a) result(c)
    type(dual), intent(in) :: a
    type(dual) :: c
    real(c_double) :: t, u
    call tally()
    t = tanh(a%re)
    u = 1d0 - t * t
    c%re = t
    c%d1 = (1d0 - c%re * c%re) * a%d1
    c%d2 = u * a%d2 - 2d0 * t * u * a%d1 * a%d1
    c%d3 = u * a%d3 - 6d0 * t * u * a%d1 * a%d2 + (4d0 * t * t * u - 2d0 * u * u) * a%d1 * a%d1 * a%d1
  end function

  impure elemental function dual_cosh(a) result(c)
    type(dual), intent(in) :: a
    type(dual) :: c
    real(c_double) :: ch, sh
    call tally()
    ch = cosh(a%re)
    sh = sinh(a%re)
    c%re = ch
    c%d1 = sh * a%d1
    c%d2 = ch * a%d1 * a%d1 + sh * a%d2
    c%d3 = sh * a%d1 * a%d1 * a%d1 + 3d0 * ch * a%d1 * a%d2 + sh * a%d3
  end function

  impure elemental function dual_acos(a) result(c)
    type(dual), intent(in) :: a
    type(dual) :: c
    real(c_double) :: s, inv
    call tally()
    s = sqrt(1d0 - a%re * a%re)
    inv = -1d0 / s
    c%re = acos(a%re)
    c%d1 = -a%d1 / sqrt(1d0 - a%re * a%re)
    c%d2 = inv * a%d2 + inv * inv * inv * a%re * a%d1 * a%d1
    c%d3 = inv * a%d3 + 3d0 * inv * inv * inv * a%re * a%d1 * a%d2 &
      + (inv * inv * inv + 3d0 * inv * inv * inv * inv * inv * a%re * a%re) * a%d1 * a%d1 * a%d1
  end function

  impure elemental function dual_atan(a) result(c)
    type(dual), intent(in) :: a
    type(dual) :: c
    real(c_double) :: den, den2
    call tally()
    den = 1d0 + a%re * a%re
    den2 = den * den
    c%re = atan(a%re)
    c%d1 = a%d1 / (1d0 + a%re * a%re)
    c%d2 = a%d2 / den - 2d0 * a%re * a%d1 * a%d1 / den2
    c%d3 = a%d3 / den - 6d0 * a%re * a%d1 * a%d2 / den2 &
      + (8d0 * a%re * a%re / (den2 * den) - 2d0 / den2) * a%d1 * a%d1 * a%d1
  end function

  impure elemental function dual_max(a, b) result(c)
    type(dual), intent(in) :: a, b
    type(dual) :: c
    call tally()
    if (a%re >= b%re) then
      c = a
    else
      c = b
    end if
  end function
end module
