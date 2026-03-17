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
import json

import pytest
from qiskit.quantum_info import SparsePauliOp

from benchpress.config import Configuration
from benchpress.predictor_gym.utils import (
    compile_with_predictor,
    get_static_predictor_backend,
)
from benchpress.utilities.io import input_circuit_properties, output_circuit_properties
from benchpress.utilities.io.hamiltonians import generate_hamiltonian_circuit
from benchpress.utilities.validation import circuit_validator
from benchpress.workouts.device_transpile import WorkoutDeviceHamlibHamiltonians
from benchpress.workouts.validation import benchpress_test_validation

STATIC_BACKEND = get_static_predictor_backend()


def pytest_generate_tests(metafunc):
    directory = Configuration.get_hamiltonian_dir("hamlib")
    ham_records = json.load(open(directory + "100_representative.json", "r"))
    for hamiltonian in ham_records:
        terms = hamiltonian.pop("ham_hamlib_hamiltonian_terms")
        coefficients = hamiltonian.pop("ham_hamlib_hamiltonian_coefficients")
        hamiltonian["ham_hamlib_hamiltonian"] = SparsePauliOp(terms, coefficients)
    metafunc.parametrize(
        "hamiltonian_info",
        ham_records,
        ids=lambda item: "ham_" + item["ham_instance"][1:-1],
    )


@benchpress_test_validation
class TestWorkoutDeviceHamlibHamiltonians(WorkoutDeviceHamlibHamiltonians):
    def test_hamlib_hamiltonians_transpile(self, benchmark, hamiltonian_info):
        """Transpile a Hamiltonian against a Predictor device."""
        if (
            STATIC_BACKEND is not None
            and hamiltonian_info["ham_qubits"] > STATIC_BACKEND.num_qubits
        ):
            pytest.skip("Circuit too large for configured Predictor device.")

        circuit = generate_hamiltonian_circuit(
            hamiltonian_info.pop("ham_hamlib_hamiltonian"), benchmark
        )
        input_circuit_properties(circuit, benchmark)

        result, backend, _ = compile_with_predictor(circuit, benchmark)
        benchmark.extra_info.update(hamiltonian_info)
        output_circuit_properties(result, backend.two_q_gate_type, benchmark)
        assert circuit_validator(result, backend)
