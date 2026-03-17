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
import json

from qiskit.transpiler import CouplingMap

from benchpress.config import Configuration, POSSIBLE_2Q_GATES


def _json_safe(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(val) for val in value]
    return str(value)


def _target_operation_names(target):
    if hasattr(target, "operation_names"):
        return list(target.operation_names)
    return sorted({instruction.name for instruction, _ in target.instructions})


def _infer_two_qubit_gate(operation_names):
    twoq_gates = sorted(set(operation_names).intersection(POSSIBLE_2Q_GATES))
    if len(twoq_gates) > 1:
        raise ValueError(
            "Only one 2Q gate type is currently supported for Predictor validation"
        )
    if len(twoq_gates) == 0:
        raise ValueError(f"No gate in {POSSIBLE_2Q_GATES} found in target basis set")
    return twoq_gates[0]


class PredictorBackend:
    """A minimal backend-like wrapper around a qiskit Target."""

    def __init__(self, target):
        self.target = target
        self.operation_names = _target_operation_names(target)
        self.num_qubits = target.num_qubits
        self.two_q_gate_type = _infer_two_qubit_gate(self.operation_names)
        coupling_map = target.build_coupling_map()
        if coupling_map is None:
            coupling_map = CouplingMap.from_full(target.num_qubits)
        self.coupling_map = coupling_map


def _predictor_options():
    return Configuration.options["predictor"]


def _device_name_to_backend(device_name):
    if device_name is None:
        return None
    from mqt.bench.targets import get_device

    return PredictorBackend(get_device(device_name))


def get_static_predictor_backend():
    """Return a configured static Predictor backend if available."""
    device_name = _predictor_options().get("device_name")
    if device_name is not None:
        try:
            return _device_name_to_backend(device_name)
        except Exception:
            return None

    backend_name = Configuration.options["general"].get("backend_name")
    if backend_name is None:
        return None
    try:
        return Configuration.backend()
    except Exception:
        return None


def compile_with_predictor(circuit, benchmark=None):
    """Compile a circuit with Predictor and return a backend wrapper for validation."""
    from mqt.predictor import qcompile

    options = _predictor_options()
    qcompile_kwargs = dict(options.get("qcompile_kwargs", {}))

    if benchmark is None:
        compiled_qc, compilation_info, selected_device = qcompile(
            circuit,
            figure_of_merit=options["figure_of_merit"],
            **qcompile_kwargs,
        )
    else:

        @benchmark
        def result():
            return qcompile(
                circuit,
                figure_of_merit=options["figure_of_merit"],
                **qcompile_kwargs,
            )

        compiled_qc, compilation_info, selected_device = result

    backend = PredictorBackend(selected_device)

    if benchmark is not None:
        benchmark.extra_info["predictor_selected_device"] = getattr(
            selected_device,
            "description",
            getattr(selected_device, "name", str(selected_device)),
        )
        benchmark.extra_info["predictor_num_qubits"] = backend.num_qubits
        benchmark.extra_info["predictor_basis_gates"] = backend.operation_names
        benchmark.extra_info["predictor_compilation_information"] = json.dumps(
            _json_safe(compilation_info), sort_keys=True
        )

    return compiled_qc, backend, compilation_info
