# Copyright 2026 QHARM Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import unittest

import numpy as np

from rovib import encode_harmonic_hamiltonian


class TestHarmonicPauliEncoding(unittest.TestCase):
    def test_encoding_matches_truncated_energies(self):
        encoded = encode_harmonic_hamiltonian([1.0, 2.0], vmax=2)
        matrix = []
        for v1 in range(3):
            for v2 in range(3):
                state = (v1 << 2) | v2
                value = 0.0
                for pauli, coefficient in encoded.items():
                    eigenvalue = np.prod(
                        [
                            1.0
                            if bit == "I"
                            else (
                                -1.0
                                if (state >> (len(pauli) - 1 - q)) & 1
                                else 1.0
                            )
                            for q, bit in enumerate(pauli)
                        ]
                    )
                    value += coefficient * eigenvalue
                matrix.append(value)
        expected = np.array(
            [v1 + 2 * v2 + 1.5 for v1 in range(3) for v2 in range(3)]
        )
        np.testing.assert_allclose(sorted(matrix), sorted(expected))

    def test_mode_one_uses_highest_qubits(self):
        encoded = encode_harmonic_hamiltonian([1.0, 2.0, 4.0], vmax=2)

        def energy(state):
            return sum(
                coefficient
                * np.prod(
                    [
                        1.0
                        if operator == "I"
                        else (
                            -1.0
                            if (state >> (len(pauli) - 1 - qubit)) & 1
                            else 1.0
                        )
                        for qubit, operator in enumerate(pauli)
                    ]
                )
                for pauli, coefficient in encoded.items()
            )

        # v=(1, 0, 0) is binary 01|00|00, i.e. integer state 16.
        self.assertAlmostEqual(energy(16), 1.5 + 1.0 + 2.0)
        self.assertAlmostEqual(energy(1), 0.5 + 1.0 + 6.0)

    def test_unused_binary_states_are_zero(self):
        encoded = encode_harmonic_hamiltonian([1.0], vmax=2)
        values = []
        for state in range(4):
            value = 0.0
            for pauli, coefficient in encoded.items():
                eigenvalue = np.prod(
                    [
                        1.0
                        if bit == "I"
                        else (
                            -1.0
                            if (state >> (len(pauli) - 1 - q)) & 1
                            else 1.0
                        )
                        for q, bit in enumerate(pauli)
                    ]
                )
                value += coefficient * eigenvalue
            values.append(value)
        np.testing.assert_allclose(values, [0.5, 1.5, 2.5, 0.0])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            encode_harmonic_hamiltonian([1.0], -1)
        with self.assertRaises(ValueError):
            encode_harmonic_hamiltonian([1.0], 1.5)
