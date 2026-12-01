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

import unittest

import numpy as np
import sigma
import tensorwrapper

from rovib import (
    AnharmonicPotential,
    HarmonicHamiltonian,
    Molecule,
    RigidRotorHamiltonian,
    RovibrationalAnsatz,
    RovibrationalBasisFunction,
    RovibrationalHamiltonian,
    VibrationalCoriolisHamiltonian,
    anharmonic_force_constants,
    build_hamiltonian_matrix,
    compute_spectra,
    coriolis_couplings,
    dominant_basis_function,
    harmonic_analysis,
    hartree_to_wavenumber,
    inertia_derivatives,
    rotational_constants,
    rovibrational_energies,
    water_molecule,
)
from rovib.constants import HARTREE_TO_CM


def _medians(tensor):
    """Returns the medians of the intervals in a tensor."""
    return np.vectorize(lambda x: x.median(), otypes=[float])(np.array(tensor))


class TestRovibrationalEnergies(unittest.TestCase):
    def test_returns(self):
        energies, eigenvectors = rovibrational_energies(
            water_molecule(), vmax=1, J=1
        )
        ansatz = RovibrationalAnsatz(3, 1, 1)
        energies = _medians(energies)
        self.assertEqual(energies.shape, (len(ansatz),))
        self.assertEqual(eigenvectors.shape, (len(ansatz), len(ansatz)))
        self.assertTrue(np.all(np.diff(energies) >= 0.0))

    def test_nstates(self):
        water = water_molecule()
        all_energies, _ = rovibrational_energies(water, vmax=1, J=1)
        energies, eigenvectors = rovibrational_energies(
            water, vmax=1, J=1, nstates=3
        )
        ansatz = RovibrationalAnsatz(3, 1, 1)
        self.assertEqual(eigenvectors.shape, (len(ansatz), 3))
        np.testing.assert_allclose(
            _medians(energies), _medians(all_energies)[:3]
        )

    def test_hamiltonian_terms(self):
        water = water_molecule()
        normal_modes, frequencies = harmonic_analysis(water)
        cubic, quartic = anharmonic_force_constants(water)
        gamma = rotational_constants(water)
        zeta = coriolis_couplings(normal_modes)
        a = inertia_derivatives(water, normal_modes)
        hamiltonian = (
            HarmonicHamiltonian(frequencies)
            + RigidRotorHamiltonian(gamma)
            + AnharmonicPotential(frequencies, cubic, quartic)
            + VibrationalCoriolisHamiltonian(frequencies, zeta, a, gamma)
            + RovibrationalHamiltonian(frequencies, zeta, a, gamma)
        )
        ansatz = RovibrationalAnsatz(water.nvib, 1, 1)
        matrix = build_hamiltonian_matrix(hamiltonian, ansatz)
        energies, _ = rovibrational_energies(water, vmax=1, J=1)
        np.testing.assert_allclose(
            _medians(energies), np.linalg.eigvalsh(matrix)
        )

    def test_rotational_terms(self):
        # With vmax = 0 the purely vibrational terms are the same constant for
        # all J, and at J = 0 the terms with rotational operators vanish, so
        # relative to J = 0 only the terms with rotational operators are left.
        water = water_molecule()
        normal_modes, frequencies = harmonic_analysis(water)
        gamma = rotational_constants(water)
        rotational = RigidRotorHamiltonian(gamma) + RovibrationalHamiltonian(
            frequencies,
            coriolis_couplings(normal_modes),
            inertia_derivatives(water, normal_modes),
            gamma,
        )
        ansatz = RovibrationalAnsatz(water.nvib, 0, 1)
        matrix = build_hamiltonian_matrix(rotational, ansatz)
        energies, _ = rovibrational_energies(water, vmax=0, J=1)
        zero_point = _medians(rovibrational_energies(water, vmax=0, J=0)[0])
        np.testing.assert_allclose(
            _medians(energies) - zero_point[0], np.linalg.eigvalsh(matrix)
        )

    def test_not_water(self):
        water = water_molecule()
        ammonia_like = Molecule(("N", "H", "H"), water.coords, water.masses)
        with self.assertRaises(ValueError):
            rovibrational_energies(ammonia_like, vmax=1)


class TestComputeSpectra(unittest.TestCase):
    def test_spectra(self):
        spectra, labels = compute_spectra(
            self.eigenvalues, self.eigenvectors, self.ansatz
        )
        np.testing.assert_allclose(_medians(spectra), [0.0, 1.0, 1.5, 3.5])
        self.assertEqual(labels, self.labels)

    def test_ground_state(self):
        spectra, labels = compute_spectra(
            self.eigenvalues,
            self.eigenvectors,
            self.ansatz,
            ground_state=sigma.IDouble(0.5),
        )
        np.testing.assert_allclose(_medians(spectra), [0.5, 1.5, 2.0, 4.0])
        self.assertEqual(labels, self.labels)

    def test_uncertainty_propagates(self):
        # [a, b] - [c, d] = [a - d, b - c], so the widths add
        widths = [0.1, 0.2, 0.3, 0.4]
        eigenvalues = tensorwrapper.Tensor(
            [
                sigma.IDouble(x - w / 2.0, x + w / 2.0)
                for x, w in zip([1.0, 2.0, 2.5, 4.5], widths)
            ]
        )
        spectra, _ = compute_spectra(
            eigenvalues, self.eigenvectors, self.ansatz
        )
        spectra = np.array(spectra)
        np.testing.assert_allclose(
            [x.width() for x in spectra], [w + widths[0] for w in widths]
        )
        np.testing.assert_allclose(
            [x.median() for x in spectra], [0.0, 1.0, 1.5, 3.5]
        )

    def setUp(self):
        # The second and third states mix the second and third basis
        # functions (with complex coefficients, as for J > 0), so the dominant
        # basis functions are out of order.
        self.ansatz = RovibrationalAnsatz(2, 1, 0)
        self.eigenvalues = tensorwrapper.Tensor(
            [sigma.IDouble(x) for x in [1.0, 2.0, 2.5, 4.5]]
        )
        self.eigenvectors = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.6, -0.8j, 0.0],
                [0.0, 0.8j, 0.6, 0.0],
                [0.0, 0.0, 0.0, -1.0],
            ]
        )
        self.labels = [self.ansatz.basis_function(i) for i in (0, 2, 1, 3)]


class TestDominantBasisFunction(unittest.TestCase):
    def test_dominant(self):
        ansatz = RovibrationalAnsatz(2, 1, 0)
        vector = np.array([0.1, -0.9, 0.3, 0.2])
        self.assertEqual(
            dominant_basis_function(vector, ansatz),
            RovibrationalBasisFunction((0, 1), 0, 0),
        )


class TestHartreeToWavenumber(unittest.TestCase):
    def test_conversion(self):
        self.assertEqual(hartree_to_wavenumber(1.0), HARTREE_TO_CM)
        np.testing.assert_allclose(
            hartree_to_wavenumber([0.5, 2.0]),
            [0.5 * HARTREE_TO_CM, 2.0 * HARTREE_TO_CM],
        )
