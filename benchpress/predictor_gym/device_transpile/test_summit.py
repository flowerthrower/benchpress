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
"""Test Predictor summit benchmarks."""

import pytest
from qiskit.circuit.library import EfficientSU2, QuantumVolume

from benchpress.config import Configuration
from benchpress.predictor_gym.utils import (
    compile_with_predictor,
    get_static_predictor_backend,
)
from benchpress.qiskit_gym.circuits import bv_all_ones, trivial_bvlike_circuit
from benchpress.utilities.io import (
    input_circuit_properties,
    output_circuit_properties,
    qasm_circuit_loader,
)
from benchpress.utilities.validation import circuit_validator
from benchpress.workouts.device_transpile import WorkoutDeviceTranspile100Q
from benchpress.workouts.validation import benchpress_test_validation

STATIC_BACKEND = get_static_predictor_backend()


def _skip_if_too_large(circuit):
    if STATIC_BACKEND is not None and circuit.num_qubits > STATIC_BACKEND.num_qubits:
        pytest.skip("Circuit too large for configured Predictor device.")


def _compile_and_validate(circuit, benchmark):
    _skip_if_too_large(circuit)
    result, backend, _ = compile_with_predictor(circuit, benchmark)
    output_circuit_properties(result, backend.two_q_gate_type, benchmark)
    assert circuit_validator(result, backend)


@benchpress_test_validation
class TestWorkoutDeviceTranspile100Q(WorkoutDeviceTranspile100Q):
    def test_QFT_100_transpile(self, benchmark):
        """Compile 100Q QFT circuit with Predictor."""
        circuit = qasm_circuit_loader(
            Configuration.get_qasm_dir("qft") + "qft_N100.qasm", benchmark
        )
        _compile_and_validate(circuit, benchmark)

    def test_QV_100_transpile(self, benchmark):
        """Compile 100Q QV circuit with Predictor."""
        circuit = QuantumVolume(100, 100, seed=12345)
        input_circuit_properties(circuit, benchmark)
        _compile_and_validate(circuit, benchmark)

    def test_circSU2_89_transpile(self, benchmark):
        """Compile 89Q circSU2 circuit with Predictor."""
        circuit = EfficientSU2(89, reps=3, entanglement="circular")
        input_circuit_properties(circuit, benchmark)
        _compile_and_validate(circuit, benchmark)

    def test_circSU2_100_transpile(self, benchmark):
        """Compile 100Q circSU2 circuit with Predictor."""
        circuit = EfficientSU2(100, reps=3, entanglement="circular")
        input_circuit_properties(circuit, benchmark)
        _compile_and_validate(circuit, benchmark)

    def test_BV_100_transpile(self, benchmark):
        """Compile 100Q BV circuit with Predictor."""
        circuit = bv_all_ones(100)
        input_circuit_properties(circuit, benchmark)
        _compile_and_validate(circuit, benchmark)

    def test_square_heisenberg_100_transpile(self, benchmark):
        """Compile 100Q square-Heisenberg circuit with Predictor."""
        circuit = qasm_circuit_loader(
            Configuration.get_qasm_dir("square-heisenberg")
            + "square_heisenberg_N100.qasm",
            benchmark,
        )
        _compile_and_validate(circuit, benchmark)

    def test_QAOA_100_transpile(self, benchmark):
        """Compile 100Q QAOA circuit with Predictor."""
        circuit = qasm_circuit_loader(
            Configuration.get_qasm_dir("qaoa") + "qaoa_barabasi_albert_N100_3reps.qasm",
            benchmark,
        )
        _compile_and_validate(circuit, benchmark)

    def test_BVlike_simplification_transpile(self, benchmark):
        """Compile a BV-like simplification circuit with Predictor."""
        circuit = trivial_bvlike_circuit(100)
        input_circuit_properties(circuit, benchmark)
        _compile_and_validate(circuit, benchmark)

    def test_clifford_100_transpile(self, benchmark):
        """Compile 100Q Clifford circuit with Predictor."""
        circuit = qasm_circuit_loader(
            Configuration.get_qasm_dir("clifford") + "clifford_100_12345.qasm",
            benchmark,
        )
        _compile_and_validate(circuit, benchmark)
