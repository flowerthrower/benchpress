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
from copy import deepcopy
from functools import lru_cache

from qiskit.transpiler import CouplingMap, Target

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


def _sanitize_target_for_predictor(target, description):
    basis_gates = Configuration.options["general"]["basis_gates"]
    sanitized = Target(
        description=description,
        num_qubits=target.num_qubits,
        dt=getattr(target, "dt", None),
        granularity=getattr(target, "granularity", 1),
        min_length=getattr(target, "min_length", 1),
        pulse_alignment=getattr(target, "pulse_alignment", 1),
        acquire_alignment=getattr(target, "acquire_alignment", 1),
        qubit_properties=getattr(target, "qubit_properties", None),
        concurrent_measurements=getattr(target, "concurrent_measurements", None),
    )

    missing_basis_gates = []
    for gate_name in basis_gates:
        if gate_name not in target.operation_names:
            missing_basis_gates.append(gate_name)
            continue
        sanitized.add_instruction(
            deepcopy(target.operation_from_name(gate_name)),
            properties=deepcopy(target[gate_name]),
            name=gate_name,
        )

    if missing_basis_gates:
        raise ValueError(
            f"Configured basis gates {missing_basis_gates} are not supported by device '{description}'."
        )

    return sanitized


def _device_name_to_backend(device_name):
    if device_name is None:
        return None

    return PredictorBackend(get_predictor_target(device_name))


def _is_qiskit_backend_name(device_name):
    return device_name.startswith("fake_") or device_name.startswith("ibm")


def register_qiskit_backend_as_predictor_device(device_name):
    from mqt.bench.targets import get_available_device_names
    from mqt.bench.targets.devices import register_device

    if device_name in get_available_device_names():
        return
    if not _is_qiskit_backend_name(device_name):
        raise ValueError(f"{device_name} is not a Qiskit backend name")

    from benchpress.qiskit_gym.utils.qiskit_backend_utils import get_qiskit_bench_backend

    backend = get_qiskit_bench_backend(device_name)
    target = _sanitize_target_for_predictor(backend.target, device_name)

    @register_device(device_name)
    def _factory():
        return deepcopy(target)


def get_predictor_target(device_name):
    from mqt.bench.targets import get_device

    try:
        return get_device(device_name)
    except Exception:
        if not _is_qiskit_backend_name(device_name):
            raise
        register_qiskit_backend_as_predictor_device(device_name)
        return get_device(device_name)


@lru_cache(maxsize=None)
def _get_rl_predictor(device_name, figure_of_merit, path_training_circuits):
    from mqt.predictor.rl import Predictor as RL_Predictor

    return RL_Predictor(
        figure_of_merit=figure_of_merit,
        device=get_predictor_target(device_name),
        path_training_circuits=path_training_circuits,
    )


def get_static_predictor_backend():
    """Return a configured static Predictor backend if available."""
    device_name = _predictor_options().get("device_name")
    if device_name is not None:
        try:
            return _device_name_to_backend(device_name)
        except Exception:
            return None
    return None


def compile_with_predictor(circuit, benchmark=None):
    """Compile a circuit with Predictor and return a backend wrapper for validation."""
    options = _predictor_options()
    device_name = options.get("device_name")
    figure_of_merit = options["figure_of_merit"]
    qcompile_kwargs = dict(options.get("qcompile_kwargs", {}))
    training_circuits_dir = options.get("training_circuits_dir")

    if device_name is not None:
        from mqt.predictor.rl import rl_compile

        selected_device = get_predictor_target(device_name)
        predictor_singleton = _get_rl_predictor(
            device_name,
            figure_of_merit,
            training_circuits_dir,
        )

        if benchmark is None:
            compiled_qc, compilation_info = rl_compile(
                circuit,
                device=selected_device,
                figure_of_merit=figure_of_merit,
                predictor_singleton=predictor_singleton,
            )
        else:

            @benchmark
            def result():
                return rl_compile(
                    circuit,
                    device=selected_device,
                    figure_of_merit=figure_of_merit,
                    predictor_singleton=predictor_singleton,
                )

            compiled_qc, compilation_info = result
    else:
        from mqt.predictor import qcompile

        if benchmark is None:
            compiled_qc, compilation_info, selected_device = qcompile(
                circuit,
                figure_of_merit=figure_of_merit,
                **qcompile_kwargs,
            )
        else:

            @benchmark
            def result():
                return qcompile(
                    circuit,
                    figure_of_merit=figure_of_merit,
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
        benchmark.extra_info["predictor_mode"] = (
            "fixed-device-rl" if device_name is not None else "device-selection"
        )
        benchmark.extra_info["predictor_compilation_information"] = json.dumps(
            _json_safe(compilation_info), sort_keys=True
        )

    return compiled_qc, backend, compilation_info
