# Copyright 2026 QHARM Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The top-level driver: from a molecule to rovibrational energies."""

import numpy as np
import tensorwrapper

from .anharmonic_potential import AnharmonicPotential
from .constants import HARTREE_TO_CM
from .coriolis import coriolis_couplings
from .diagonalize import subspace_diagonalize
from .hamiltonian import Hamiltonian
from .harmonic_hamiltonian import HarmonicHamiltonian
from .inertia import inertia_derivatives, rotational_constants
from .matrix_elements.hamiltonian_matrix import build_hamiltonian_matrix
from .rigid_rotor_hamiltonian import RigidRotorHamiltonian
from .rovibrational_hamiltonian import RovibrationalHamiltonian
from .vibrational_coriolis_hamiltonian import VibrationalCoriolisHamiltonian
from .water_params import anharmonic_force_constants, harmonic_analysis
from .wavefunction.rovibrational_ansatz import RovibrationalAnsatz


def rovibrational_energies(molecule, vmax, J=0, nstates=None):
    """Computes the rovibrational energies of a molecule.

    The Hamiltonian is the harmonic oscillator Hamiltonian |HHO|, the rigid
    rotor Hamiltonian |HRR|, the anharmonic potential |Vanharm|, the
    vibrational Coriolis Hamiltonian |HvibCor|, and the rovibrational coupling
    Hamiltonian |Hrovib|. The harmonic and anharmonic parameters are
    hard-coded for water. The eigenvectors are expressed in
    ``RovibrationalAnsatz(molecule.nvib, vmax, J)``. See
    :func:`~rovib.diagonalize.subspace_diagonalize` for how the eigenpairs
    are computed.

    :param molecule: The molecule, at its minimum energy geometry, with its
        center of mass at the origin.
    :type molecule: Molecule
    :param vmax: The maximum vibrational quantum number of each mode.
    :type vmax: int
    :param J: The total angular momentum quantum number.
    :type J: int
    :param nstates: The number of energies to compute. Defaults to all of
        them, i.e., the number of basis functions in the ansatz.
    :type nstates: int or None
    :return: The ``nstates`` lowest energies in hartree (in ascending order),
        as ``sigma.IDouble`` objects, and the corresponding eigenvectors (as
        columns).
    :rtype: tuple of (tensorwrapper.Tensor, numpy.ndarray)
    :raises ValueError: If ``molecule`` is not water or if ``nstates`` is not
        between 1 and the number of basis functions in the ansatz.
    """
    normal_modes, frequencies = harmonic_analysis(molecule)
    cubic, quartic = anharmonic_force_constants(molecule)
    gamma = rotational_constants(molecule)

    H_harm = HarmonicHamiltonian(frequencies)
    H_rr = RigidRotorHamiltonian(gamma)
    H_anharm = AnharmonicPotential(frequencies, cubic, quartic)
    zeta = coriolis_couplings(normal_modes)
    a = inertia_derivatives(molecule, normal_modes)
    H_vib_cor = VibrationalCoriolisHamiltonian(frequencies, zeta, a, gamma)
    H_rovib = RovibrationalHamiltonian(frequencies, zeta, a, gamma)

    hamiltonian = Hamiltonian((H_harm, H_rr, H_anharm, H_vib_cor, H_rovib))
    ansatz = RovibrationalAnsatz(molecule.nvib, vmax, J)
    matrix = build_hamiltonian_matrix(hamiltonian, ansatz)
    if nstates is None:
        nstates = len(ansatz)
    return subspace_diagonalize(matrix, nstates)


def compute_spectra(eigenvalues, eigenvectors, ansatz, ground_state=None):
    """Computes the spectra and labels each state with a basis function.

    The spectra are the eigenvalues minus the ground state energy. They are
    computed with TensorWrapper, so the uncertainty in the eigenvalues and
    the ground state energy propagates to the spectra. Each state is labeled
    by its dominant basis function (see :func:`dominant_basis_function`).

    :param eigenvalues: The energies of the states in ascending order, as
        ``sigma.IDouble`` objects.
    :type eigenvalues: tensorwrapper.Tensor
    :param eigenvectors: The eigenvectors (as columns), expressed in
        ``ansatz``.
    :type eigenvectors: numpy.ndarray
    :param ansatz: The ansatz the eigenvectors are expressed in.
    :type ansatz: RovibrationalAnsatz
    :param ground_state: The ground state energy. Defaults to the first (i.e.,
        lowest) eigenvalue.
    :type ground_state: sigma.IDouble or None
    :return: The spectra, in the units of ``eigenvalues``, and the dominant
        basis function of each state. The i-th label is for the i-th energy.
    :rtype: tuple of (tensorwrapper.Tensor, list of
        RovibrationalBasisFunction)
    """
    energies = np.array(eigenvalues)
    if ground_state is None:
        ground_state = energies[0]

    # N.b. TensorWrapper does not broadcast, so the ground state energy is
    # subtracted from every eigenvalue by subtracting a tensor filled with it.
    ground_states = np.full(energies.shape, ground_state, dtype=object)
    ground_states = tensorwrapper.Tensor(ground_states)
    spectra = tensorwrapper.Tensor()
    spectra["i"] = eigenvalues["i"] - ground_states["i"]

    labels = [
        dominant_basis_function(eigenvectors[:, i], ansatz)
        for i in range(eigenvectors.shape[1])
    ]
    return spectra, labels


def dominant_basis_function(eigenvector, ansatz):
    """Returns the basis function that contributes most to an eigenvector.

    :param eigenvector: The eigenvector's coefficients in ``ansatz``.
    :type eigenvector: numpy.ndarray
    :param ansatz: The ansatz the eigenvector is expressed in.
    :type ansatz: RovibrationalAnsatz
    :return: The basis function with the largest coefficient magnitude.
    :rtype: RovibrationalBasisFunction
    """

    # N.b. np.argmax(np.abs(...)) is the index of the largest absolute value.
    return ansatz.basis_function(int(np.argmax(np.abs(eigenvector))))


def hartree_to_wavenumber(energy):
    """Converts energies from hartree to wavenumbers.

    :param energy: The energies in hartree.
    :type energy: numpy.ndarray
    :return: The energies in cm^-1.
    :rtype: numpy.ndarray
    """
    return np.asarray(energy) * HARTREE_TO_CM
