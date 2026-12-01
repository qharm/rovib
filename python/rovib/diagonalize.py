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
"""Diagonalization of the Hamiltonian matrix."""

import numpy as np
import parallelzone
import sigma
import tensorwrapper

# N.b. TensorWrapper's tensors use MPI (through ParallelZone). ParallelZone
# initializes MPI when the first RuntimeView is created and finalizes it when
# that RuntimeView is destroyed, and MPI can not be reinitialized. Without a
# RuntimeView that lives as long as rovib, tensor operations abort.
_RUNTIME = parallelzone.runtime.RuntimeView()


def subspace_diagonalize(matrix, nstates):
    """Computes the lowest eigenvalues and eigenvectors of a matrix.

    The current implementation diagonalizes the entire matrix with
    :func:`numpy.linalg.eigh` and keeps the ``nstates`` lowest eigenpairs.
    Each eigenvalue is stored as an interval of zero width, i.e., the
    eigenvalues are treated as exact. Storing them as intervals lets later
    operations propagate their uncertainty. The eigenvectors of a Hermitian
    matrix may be complex, and Sigma has no complex intervals, so the
    eigenvectors are returned as a NumPy array.

    :param matrix: The Hermitian matrix to diagonalize.
    :type matrix: numpy.ndarray
    :param nstates: The number of eigenpairs to compute.
    :type nstates: int
    :return: The ``nstates`` lowest eigenvalues (in ascending order), as
        ``sigma.IDouble`` objects, and the corresponding eigenvectors (as
        columns).
    :rtype: tuple of (tensorwrapper.Tensor, numpy.ndarray)
    :raises ValueError: If ``nstates`` is not between 1 and the number of
        rows in ``matrix``.
    """
    nrows = matrix.shape[0]
    if not 1 <= nstates <= nrows:
        raise ValueError(f"nstates must be between 1 and {nrows}.")
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)

    # N.b. sigma.IDouble(x) is the interval [x, x].
    intervals = [sigma.IDouble(x) for x in eigenvalues[:nstates]]
    return tensorwrapper.Tensor(intervals), eigenvectors[:, :nstates]
