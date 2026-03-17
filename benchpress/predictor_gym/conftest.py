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
import importlib.metadata

from benchpress.config import Configuration


def _predictor_version():
    for dist_name in ("mqt.predictor", "mqt-predictor"):
        try:
            return importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "unknown"


PREDICTOR_VERSION = _predictor_version()
FIGURE_OF_MERIT = Configuration.options["predictor"]["figure_of_merit"]


def pytest_report_header(config):
    """Add Predictor configuration to the pytest CLI header."""
    ret = [
        f"mqt.predictor: {PREDICTOR_VERSION}",
        f"predictor_figure_of_merit: {FIGURE_OF_MERIT}",
    ]
    device_name = Configuration.options["predictor"].get("device_name")
    if device_name is not None:
        ret.append(f"predictor_device_name: {device_name}")
    if hasattr(config.known_args_namespace, "timeout_skip_list"):
        ret.append(
            f"timeout_skip_list: {config.known_args_namespace.timeout_skip_list}"
        )
    return ret


def pytest_benchmark_update_json(config, benchmarks, output_json):
    """Adds Predictor metadata to the pytest-benchmark report."""
    output_json["predictor_info"] = {
        "mqt_predictor": PREDICTOR_VERSION,
        "figure_of_merit": FIGURE_OF_MERIT,
        "device_name": Configuration.options["predictor"].get("device_name"),
    }
