.. _theory_resistivity:

===========
Resistivity
===========

For metals, ``cal_mode: resistivity`` computes the phonon-limited
conductivity tensor using the Boltzmann transport equation (BTE)
and inverts it at the requested temperature.

Resistivity from the Conductivity Tensor
----------------------------------------

The :ref:`BTE approach <theory_conductivity>` gives the conductivity tensor as

.. math::

    \sigma_{\alpha\beta}(T)
    = -\frac{e}{V_{\mathrm{uc}}}\sum_\nu
    \int_{\mathrm{BZ}}\frac{d^3k}{\Omega_{\mathrm{BZ}}}
    v_{\nu\mathbf{k}\alpha}\partial_{E_\beta}f_{\nu\mathbf{k}},

where :math:`\partial_{E_\beta}f_{\nu\mathbf{k}}` is the distribution response
at zero electric field. The band sum must include all spin states, or the
corresponding spin degeneracy factor must be included explicitly.

The resistivity tensor is the matrix inverse of the conductivity tensor:

.. math::

    \boldsymbol{\rho}(T)=\boldsymbol{\sigma}(T)^{-1},
    \qquad
    \rho_{\alpha\beta}(T)=[\boldsymbol{\sigma}(T)^{-1}]_{\alpha\beta}.

This relation applies when the conductivity matrix is invertible. Only when
that matrix is diagonal does :math:`\rho_{\alpha\alpha}=1/\sigma_{\alpha\alpha}`
hold component by component. The tensor approach can describe anisotropic
metals within the scattering mechanisms and approximations included in the
BTE calculation.

For collinear spins, both channels carry current in parallel. Add their
conductivities before inversion.

.. math::

    \boldsymbol{\rho} =
    (\boldsymbol{\sigma}_{\uparrow} + \boldsymbol{\sigma}_{\downarrow})^{-1}.

For a two-dimensional metal in the xy plane, invert the in-plane sheet
conductance to obtain the sheet resistance in ohms per square.

.. _theory_transport_spectrum:

Transport Eliashberg Spectral Function
--------------------------------------

Use ``cal_mode: transport_spectrum`` to analyze the phonons that contribute
to current relaxation. These scalar spectra use a Fermi-surface approximation
and an isotropic description of transport. To fix the normalization, the formulas
in this section refer to a nonmagnetic, spin-degenerate metal:
:math:`N_F=N(\varepsilon_F)` is the density of electronic states per unit cell,
per unit energy, and per spin, and the band sums include one copy of each
spin-degenerate band. The variable :math:`\omega` denotes angular frequency,
so the phonon energy is :math:`\hbar\omega`.

The Eliashberg spectral function is

.. math::

    \alpha^2F(\omega)
    = \frac{1}{2}\sum_b\int_{\mathrm{BZ}}
    \frac{d^3q}{\Omega_{\mathrm{BZ}}}
    \omega_{\mathbf{q}b}\lambda_{\mathbf{q}b}
    \delta(\omega-\omega_{\mathbf{q}b}),

where the mode-resolved electron-phonon coupling constant is

.. math::

    \lambda_{\mathbf{q}b}
    = \frac{2}{\hbar N_F\omega_{\mathbf{q}b}}
    \sum_{\mu\nu}\int_{\mathrm{BZ}}\frac{d^3k}{\Omega_{\mathrm{BZ}}}
    |g_{\mu\nu b}(\mathbf{k},\mathbf{q})|^2
    \delta(\varepsilon_{\nu\mathbf{k}}-\varepsilon_F)
    \delta(\varepsilon_{\mu\mathbf{k+q}}-\varepsilon_F).

Here, :math:`\varepsilon_F` is the Fermi energy,
:math:`g_{\mu\nu b}(\mathbf{k},\mathbf{q})` is an electron-phonon coupling
matrix element with units of energy, and :math:`\Omega_{\mathrm{BZ}}` is the
Brillouin-zone volume. The factor of 2 accounts for spin degeneracy in a nonmagnetic system. 
For collinear spin-polarized calculations, each spin channel is treated separately, 
so this factor is 1. This distinction is handled explicitly in the code.
These conventions give the dimensionless total coupling

.. math::

    \lambda
    = \sum_b\int_{\mathrm{BZ}}\frac{d^3q}{\Omega_{\mathrm{BZ}}}
    \lambda_{\mathbf{q}b}
    = 2\int_0^\infty\frac{d\omega}{\omega}\alpha^2F(\omega).

To describe current relaxation, **QTrans** uses the velocity factor associated
with the momentum relaxation time approximation (MRTA):

.. math::

    \eta_{\nu\mathbf{k},\mu\mathbf{k+q}}
    = 1-\frac{\mathbf{v}_{\nu\mathbf{k}}\cdot
    \mathbf{v}_{\mu\mathbf{k+q}}}{|\mathbf{v}_{\nu\mathbf{k}}|^2}.

For equal initial and final speed, this factor reduces to
:math:`1-\cos\theta`, where :math:`\theta` is the angle between the two
velocities. It suppresses forward scattering and emphasizes processes that
relax the current. Inserting this factor gives

.. math::

    \lambda_{\mathrm{tr},\mathbf{q}b}
    ={}& \frac{2}{\hbar N_F\omega_{\mathbf{q}b}}
    \sum_{\mu\nu}\int_{\mathrm{BZ}}\frac{d^3k}{\Omega_{\mathrm{BZ}}}
    |g_{\mu\nu b}(\mathbf{k},\mathbf{q})|^2 \\
    &\times\delta(\varepsilon_{\nu\mathbf{k}}-\varepsilon_F)
    \delta(\varepsilon_{\mu\mathbf{k+q}}-\varepsilon_F)
    \eta_{\nu\mathbf{k},\mu\mathbf{k+q}},

and the transport spectral function is

.. math::

    \alpha_{\mathrm{tr}}^2F(\omega)
    = \frac{1}{2}\sum_b\int_{\mathrm{BZ}}
    \frac{d^3q}{\Omega_{\mathrm{BZ}}}
    \omega_{\mathbf{q}b}\lambda_{\mathrm{tr},\mathbf{q}b}
    \delta(\omega-\omega_{\mathbf{q}b}).
