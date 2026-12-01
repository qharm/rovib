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

from rovib import subspace_diagonalize


def _medians(tensor):
    """Returns the medians of the intervals in a tensor."""
    return np.vectorize(lambda x: x.median(), otypes=[float])(np.array(tensor))


class TestSubspaceDiagonalize(unittest.TestCase):
    def test_shapes(self):
        for nstates in (1, 2, 3):
            with self.subTest(nstates=nstates):
                values, vectors = subspace_diagonalize(self.matrix, nstates)
                self.assertEqual(np.array(values).shape, (nstates,))
                self.assertEqual(vectors.shape, (3, nstates))

    def test_values(self):
        values, vectors = subspace_diagonalize(self.matrix, 2)
        corr_values, corr_vectors = np.linalg.eigh(self.matrix)
        np.testing.assert_allclose(_medians(values), corr_values[:2])
        np.testing.assert_allclose(vectors, corr_vectors[:, :2])

    def test_zero_width(self):
        values, _ = subspace_diagonalize(self.matrix, 3)
        for x in np.array(values):
            self.assertEqual(x.width(), 0.0)

    def test_complex(self):
        matrix = np.array([[1.0, 0.5j], [-0.5j, 2.0]])
        values, vectors = subspace_diagonalize(matrix, 1)
        corr_values, corr_vectors = np.linalg.eigh(matrix)
        np.testing.assert_allclose(_medians(values), corr_values[:1])
        np.testing.assert_allclose(vectors, corr_vectors[:, :1])

    def test_bad_nstates(self):
        for nstates in (0, 4):
            with self.subTest(nstates=nstates):
                with self.assertRaises(ValueError):
                    subspace_diagonalize(self.matrix, nstates)

    def setUp(self):
        self.matrix = np.array(
            [[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]]
        )
