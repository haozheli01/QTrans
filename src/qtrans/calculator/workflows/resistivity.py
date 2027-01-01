"""Metallic BTE resistivity and independent transport spectra."""

from pathlib import Path

import numpy as np

from qtrans.calculator.electrons import band_energies
from qtrans.core.constants import QTcts
from qtrans.core.timing import section


def resistivity_tensor(conductivity, system_2D=False):
    """Invert total conductivity in S/m (3D) or sheet conductance in S (2D)."""
    sigma = np.asarray(conductivity, dtype=float)
    if sigma.shape == (2, 3, 3):
        # Parallel spin channels carry current under the same electric field.
        sigma = sigma.sum(axis=0)
    if sigma.shape != (3, 3):
        raise ValueError("Expected one 3x3 conductivity tensor or two collinear spin tensors.")
    if system_2D:
        # The out-of-plane null direction is absent from the sheet response.
        sigma = sigma[:2, :2]
    if not np.isfinite(sigma).all() or np.linalg.matrix_rank(sigma) < len(sigma):
        raise ValueError("Singular or non-finite conductivity. Check the k/q meshes, band "
                         "selection and scattering rates before computing resistivity.")
    # 1 ohm m = 1e8 micro-ohm cm. Sheet resistance is already in ohms.
    rho = np.linalg.inv(sigma) * (1.0 if system_2D else 1.e8)
    if not np.isfinite(rho).all():
        raise ValueError("Non-finite resistivity after conductivity inversion.")
    return rho


class _ResistivityMixin:
    def resistivity_cal(self):
        """Use the full-precision metallic conductivity from the selected BTE solver."""
        with section("conductivity", "conductivity_cal"):
            sigma = self.conductivity_cal()
        rho = resistivity_tensor(sigma, self.system_2D)
        if self.rank == 0:
            quantity = "Sheet resistance (Ohm/sq)" if self.system_2D else "Resistivity (micro-Ohm cm)"
            axes = "xy" if self.system_2D else "xyz"
            label = f"{self.mob_level.upper()} {quantity}"
            print(f"{label}  (rows and columns: {', '.join(axes)})")
            for axis, row in zip(axes, rho):
                print(f"  {axis}  " + "  ".join(f"{x:14.6e}" for x in row))
            path = Path(self.outdir) / "resistivity.dat"
            with section("IO", "write_resistivity"):
                np.savetxt(path, rho, header=f"{label}; rows and columns: {', '.join(axes)}")
            print(f"Saved {path}")
        return rho

    def transport_spectrum_cal(self):
        """Compute ordinary and transport Eliashberg spectra on the full mesh."""
        irr_k_grid, self.weight_k, k_grid, _ = self._get_ir_reciprocal_mesh(self.k_size, auxiliary_info=True)
        q_grid = self._get_monkhorst_pack(self.q_size, return_frac=True)
        self.weight_q = np.ones(len(q_grid)) / len(q_grid)
        nks = len(k_grid)
        nbands = len(self.bands_indices)

        if self.spinor_mode == 'none' or self.spinor_mode == 'collinear':
            if self.has_unpair_electron:
                num_electron_include = \
                    len(np.array(self.bands_indices)[self.bands_indices < self.CBM_band_index]) * 2 + 1 - \
                    self.doping_charge
            else:
                num_electron_include = \
                    len(np.array(self.bands_indices)[self.bands_indices < self.CBM_band_index]) * 2 - \
                    self.doping_charge
        elif self.spinor_mode == 'nc':
            num_electron_include = \
                    len(np.array(self.bands_indices)[self.bands_indices < self.CBM_band_index]) - self.doping_charge
        
        if self.spinor_mode == 'none':
            self.weight_k *= 2.0
        else:
            self.weight_k *= 1.0

        # get fermi energy and fermi dos
        split_sections = np.zeros(self.rank_size, dtype=int)
        for i in range(len(irr_k_grid)):
            split_sections[i%self.rank_size] += 1
        split_sections = np.cumsum(split_sections, axis=0)
        irr_k_grid_all = np.split(irr_k_grid, indices_or_sections=split_sections, axis=0)
        local_grid = irr_k_grid_all[self.rank]
        enks_local = band_energies(self, local_grid, self.bands_indices)
        if self.spinor_mode == 'collinear':
            enks_local = enks_local.reshape(2 * nbands, len(local_grid))
        if self.rank == 0:
            enks_all = [None] * self.rank_size
        else:
            enks_all = None
        self.comm.Barrier()
        enks_all = self.comm.gather(enks_local, root=0)
        if self.rank == 0:
            enks = np.concatenate(enks_all, axis=-1) # (2*nbands, nks) for collinear case, else (nbands, nks)
            # get the fermi energy and dos of fermi level (self.efermi and dos_ef will bcast to all ranks).
            self.efermi = self._get_fermi_level_metal(enks, self.smeark, self.gauss_type, num_electron_include) + self.fermi_shift
            # N(Ef) in formula is the DOS per spin
            if self.spinor_mode == 'collinear':
                # if collinear, dos_ef is a two elements list.
                dos_ef = [self._get_ef_dos(enks[:nbands], self.efermi, self.inv_smeark, self.gauss_type), self._get_ef_dos(enks[nbands:], self.efermi, self.inv_smeark, self.gauss_type)]
                if self.rank == 0:
                    print("Calculation conduct on a collinear system.")
                    print("Fermi energy = {} eV\nDOS of Fermi level (spin up) = {}\nDOS of Fermi level (spin down) = {}".format(
                        self.efermi * QTcts.HARTREEtoEV, dos_ef[0] / QTcts.HARTREEtoEV, dos_ef[1] / QTcts.HARTREEtoEV))
                    print('-'*100)
            else:
                dos_ef = self._get_ef_dos(enks, self.efermi, self.inv_smeark, self.gauss_type) / 2.0
                if self.rank == 0:
                    print("Fermi energy = {} eV\nDOS of Fermi level (spin factor not included) = {}".format(self.efermi * QTcts.HARTREEtoEV, dos_ef / QTcts.HARTREEtoEV))
                    print('-'*100)
            ele_data_tmp = [self.efermi, dos_ef]
        else:
            ele_data_tmp = None
        ele_data_tmp = self.comm.bcast(ele_data_tmp, root=0)
        self.efermi, dos_ef = ele_data_tmp
        self.weight_k = (2.0 if self.spinor_mode == 'none' else 1.0) / nks
        if self.spinor_mode == 'collinear':
            spectrum = (self.transport_eliashberg_function_cal_epc_iso_collinear_sparse
                        if self.read_sparse_grad_mat else self.transport_eliashberg_function_cal_epc_iso_collinear_dense)
            header = "omega[meV]    a2F_tr_spin1    a2F_tr_spin2    a2F_spin1       a2F_spin2"
        else:
            spectrum = (self.transport_eliashberg_function_cal_epc_iso_sparse
                        if self.read_sparse_grad_mat else self.transport_eliashberg_function_cal_epc_iso_dense)
            header = "omega[meV]    a2F_tr          a2F"
        omegas, a2f, a2f_tr, _ = spectrum(k_grid, q_grid, dos_ef)
        if self.rank == 0:
            data = np.column_stack((omegas * QTcts.HARTREEtoMEV, a2f_tr, a2f))
            np.savetxt(Path(self.outdir) / "a2f.dat", data, fmt="%.10f", delimiter="    ", header=header)
