subroutine fh2_sw_energy(r_fh1, r_hh, r_fh2, v) bind(c, name="fh2_sw_energy")
  use iso_c_binding
  implicit none
  real(c_double), intent(in), value :: r_fh1, r_hh, r_fh2
  real(c_double), intent(out) :: v
  real*8 :: raw
  integer, save :: ready = 0
  if (ready == 0) then
    call prepot
    ready = 1
  end if
  call sw(r_fh1, r_hh, r_fh2, raw)
  v = raw
end subroutine
