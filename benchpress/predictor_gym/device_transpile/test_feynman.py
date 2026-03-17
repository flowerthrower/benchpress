# This code is part of Qiskit.
#
# (C) Copyright IBM 2024.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
"""Test Predictor transpilation against a device."""
import os

import pytest

from benchpress.config import Configuration
from benchpress.predictor_gym.utils import (
    compile_with_predictor,
    get_static_predictor_backend,
)
from benchpress.utilities.io import qasm_circuit_loader, output_circuit_properties
from benchpress.utilities.validation import circuit_validator
from benchpress.workouts.device_transpile import WorkoutDeviceFeynman
from benchpress.workouts.validation import benchpress_test_validation

STATIC_BACKEND = get_static_predictor_backend()


def pytest_generate_tests(metafunc):
    directory = Configuration.get_qasm_dir("feynman")
    file_list = [x for x in os.listdir(directory) if x.endswith(".qasm")]
    metafunc.parametrize("filename", file_list)


@benchpress_test_validation
class TestWorkoutDeviceFeynman(WorkoutDeviceFeynman):
    def test_feynman_transpile(self, benchmark, filename):
        """Transpile a feynman benchmark qasm file with Predictor."""
        circuit = qasm_circuit_loader(
            f"{Configuration.get_qasm_dir('feynman')}{filename}", benchmark
        )
        if STATIC_BACKEND is not None and circuit.num_qubits > STATIC_BACKEND.num_qubits:
            pytest.skip("Circuit too large for configured Predictor device.")

        result, backend, _ = compile_with_predictor(circuit, benchmark)
        output_circuit_properties(result, backend.two_q_gate_type, benchmark)
        assert circuit_validator(result, backend)
