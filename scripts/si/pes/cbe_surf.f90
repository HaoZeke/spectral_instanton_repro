subroutine cbe_count_surf()
  implicit none
  integer, save :: n = 0
  n = n + 1
  open(unit=191, file='cbe_surf.count', status='replace')
  write(191, '(i12)') n
  close(191)
end subroutine

subroutine cbe_count_hess()
  implicit none
  integer, save :: n = 0
  n = n + 1
  open(unit=192, file='cbe_hess.count', status='replace')
  write(192, '(i12)') n
  close(192)
end subroutine

subroutine surf(v, coord, dx, n3tm)
  implicit none
  integer, intent(in) :: n3tm
  double precision, intent(in) :: coord(n3tm)
  double precision, intent(out) :: v, dx(n3tm)
  double precision :: cart(6,3), en
  integer, parameter :: natom = 25, isurf = 5, jsurf = 15
  double precision :: pengygs, pengyes(isurf), pengyij(jsurf)
  double precision :: dgscart(natom,3), descart(natom,3,isurf), dijcart(natom,3,jsurf)
  common /usrocm/ pengygs, pengyes, pengyij, dgscart, descart, dijcart
  integer :: a, c
  call cbe_count_surf()
  do a = 1, 6
    do c = 1, 3
      cart(a,c) = coord((a-1)*3+c)
    end do
  end do
  call ch4hpot_inter(cart, en)
  v = en
  dx = 0.0d0
  do a = 1, 6
    do c = 1, 3
      dx((a-1)*3+c) = dgscart(a,c)
    end do
  end do
end subroutine

subroutine setup(n3tm)
  implicit none
  integer, intent(in) :: n3tm
  if (n3tm < 18) stop 'CBE setup needs 18 coordinates'
  call prepot()
end subroutine
