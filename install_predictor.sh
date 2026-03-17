#!/bin/bash
set -euo pipefail

uv sync --extra predictor --extra qiskit
uv pip install \
  bqskit \
  matplotlib \
  mqt.bench \
  pytket \
  pytket-qiskit \
  qiskit-ibm-runtime \
  qiskit-ibm-transpiler \
  sb3-contrib \
  tensorboard \
  tqdm
uv pip install --no-deps git+https://github.com/munich-quantum-toolkit/predictor.git@qce-experiments
