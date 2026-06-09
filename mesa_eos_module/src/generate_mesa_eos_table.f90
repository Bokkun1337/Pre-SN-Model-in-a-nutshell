program generate_mesa_eos_table
   use eos_def
   use eos_lib
   use chem_def
   use chem_lib
   use const_lib
   use math_lib

   implicit none

   integer, parameter :: species = 5
   integer, parameter :: io16_local = 1, isi28_local = 2, ife56_local = 3, ico55_local = 4, ini56_local = 5
   ! Keep roughly the original ~0.04 dex temperature spacing while
   ! extending the table from logT=10 to logT=11.
   integer, parameter :: n_rho = 31, n_T = 57, n_xsi = 11, n_ye = 13
   real(dp), parameter :: logRho_min = 6.0_dp, logRho_max = 10.0_dp
   real(dp), parameter :: logT_min = 8.8_dp, logT_max = 11.0_dp
   real(dp), parameter :: xsi_min = 0.0_dp, xsi_max = 0.95_dp
   real(dp), parameter :: ye_min = 0.44_dp, ye_max = 0.50_dp
   real(dp), parameter :: xother_core = 0.05_dp
   real(dp), parameter :: xother_burn = 0.20_dp
   real(dp), parameter :: ye_fe = 26.0_dp / 56.0_dp
   real(dp), parameter :: ye_co = 27.0_dp / 55.0_dp
   real(dp), parameter :: ye_ni = 28.0_dp / 56.0_dp

   integer :: handle, ierr
   integer, pointer, dimension(:) :: net_iso, chem_id
   real(dp) :: xa(species)
   real(dp), dimension(num_eos_basic_results) :: res, d_dlnd, d_dlnT, d_dabar, d_dzbar
   real(dp), dimension(num_eos_d_dxa_results, species) :: d_dxa
   character(len=256) :: mesa_path, out_core, out_burn

   call get_command_argument(1, mesa_path)
   call get_command_argument(2, out_core)
   call get_command_argument(3, out_burn)
   if (len_trim(mesa_path) == 0) mesa_path = '/Users/kubo/MESA/mesa-24.08.1'
   if (len_trim(out_core) == 0) out_core = 'mesa_eos_core_table.csv'
   if (len_trim(out_burn) == 0) out_burn = 'mesa_eos_burn_table.csv'

   ierr = 0
   call const_init(trim(mesa_path), ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'
   call eos_init(trim(mesa_path), .true., ierr)
   if (ierr /= 0) stop 'eos_init failed'

   handle = alloc_eos_handle(ierr)
   if (ierr /= 0) stop 'alloc_eos_handle failed'

   allocate(net_iso(num_chem_isos), chem_id(species), stat=ierr)
   if (ierr /= 0) stop 'allocate failed'
   net_iso(:) = 0
   chem_id(io16_local) = io16
   chem_id(isi28_local) = isi28
   chem_id(ife56_local) = ife56
   chem_id(ico55_local) = ico55
   chem_id(ini56_local) = ini56
   net_iso(io16) = io16_local
   net_iso(isi28) = isi28_local
   net_iso(ife56) = ife56_local
   net_iso(ico55) = ico55_local
   net_iso(ini56) = ini56_local

   call write_zone_table(handle, chem_id, net_iso, xa, xother_core, trim(out_core), ierr)
   if (ierr /= 0) stop 'core table failed'
   call write_zone_table(handle, chem_id, net_iso, xa, xother_burn, trim(out_burn), ierr)
   if (ierr /= 0) stop 'burn table failed'

   deallocate(net_iso, chem_id)
   call free_eos_handle(handle)
   call eos_shutdown()

contains

   subroutine write_zone_table(handle, chem_id, net_iso, xa, xother_fixed, outfile, ierr)
      integer, intent(in) :: handle
      integer, pointer, intent(in) :: chem_id(:)
      integer, pointer, intent(in) :: net_iso(:)
      real(dp), intent(inout) :: xa(species)
      real(dp), intent(in) :: xother_fixed
      character(len=*), intent(in) :: outfile
      integer, intent(out) :: ierr

      integer :: iu, i_rho, i_T, i_xsi, i_ye
      real(dp) :: logRho, logT, rho, T, xsi, ye_target
      ierr = 0

      open(newunit=iu, file=outfile, status='replace', action='write', iostat=ierr)
      if (ierr /= 0) return
      write(iu,'(A)') 'logRho,logT,Xsi,Ye,lnPgas,lnE,lnS,Cv,gamma1,eta'

      do i_rho = 1, n_rho
         logRho = logRho_min + (i_rho - 1) * (logRho_max - logRho_min) / max(1, n_rho - 1)
         rho = 10.0_dp ** logRho
         do i_T = 1, n_T
            logT = logT_min + (i_T - 1) * (logT_max - logT_min) / max(1, n_T - 1)
            T = 10.0_dp ** logT
            do i_xsi = 1, n_xsi
               xsi = xsi_min + (i_xsi - 1) * (xsi_max - xsi_min) / max(1, n_xsi - 1)
               do i_ye = 1, n_ye
                  ye_target = ye_min + (i_ye - 1) * (ye_max - ye_min) / max(1, n_ye - 1)
                  call set_mixture(xa, xsi, ye_target, xother_fixed)
                  call eosDT_get( &
                     handle, species, chem_id, net_iso, xa, &
                     rho, logRho, T, logT, res, d_dlnd, d_dlnT, d_dxa, ierr)
                  if (ierr /= 0) then
                     close(iu)
                     return
                  end if
                  write(iu,'(ES24.16E3,",",ES24.16E3,",",ES24.16E3,",",ES24.16E3,",",ES24.16E3,",",ES24.16E3,",",ES24.16E3,",",ES24.16E3,",",ES24.16E3,",",ES24.16E3)') &
                     logRho, logT, xsi, ye_target, &
                     res(i_lnPgas), res(i_lnE), res(i_lnS), &
                     res(i_Cv), res(i_gamma1), res(i_eta)
               end do
            end do
         end do
      end do
      close(iu)
   end subroutine write_zone_table

   subroutine set_mixture(xa, xsi, ye_target, xother_fixed)
      real(dp), intent(out) :: xa(species)
      real(dp), intent(in) :: xsi, ye_target, xother_fixed
      real(dp) :: xige, ye_ige, frac_lo, frac_hi, xfe, xco, xni
      real(dp) :: heavy_support

      xa(:) = 0.0_dp
      xa(io16_local) = max(0.0_dp, min(xother_fixed, 1.0_dp))
      xa(isi28_local) = max(0.0_dp, min(xsi, 1.0_dp - xa(io16_local)))
      xige = max(0.0_dp, 1.0_dp - xa(io16_local) - xa(isi28_local))

      if (xige <= 1.0d-12) then
         xa(ife56_local) = 0.0_dp
         xa(ico55_local) = 0.0_dp
         xa(ini56_local) = 0.0_dp
         return
      end if

      heavy_support = xa(io16_local) * 0.5_dp + xa(isi28_local) * 0.5_dp
      ye_ige = (ye_target - heavy_support) / xige
      ye_ige = max(ye_fe, min(ye_ni, ye_ige))

      if (ye_ige >= ye_co) then
         frac_hi = (ye_ige - ye_co) / max(ye_ni - ye_co, 1.0d-12)
         frac_lo = 1.0_dp - frac_hi
         xfe = 0.0_dp
         xco = xige * frac_lo
         xni = xige * frac_hi
      else
         frac_hi = (ye_ige - ye_fe) / max(ye_co - ye_fe, 1.0d-12)
         frac_lo = 1.0_dp - frac_hi
         xfe = xige * frac_lo
         xco = xige * frac_hi
         xni = 0.0_dp
      end if

      xa(ife56_local) = xfe
      xa(ico55_local) = xco
      xa(ini56_local) = xni
   end subroutine set_mixture

end program generate_mesa_eos_table
