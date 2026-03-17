#!/usr/bin/env python3
"""Train the Predictor device-selection model using Benchpress config."""

from __future__ import annotations

import logging
from pathlib import Path

from benchpress.config import Configuration
from benchpress.predictor_gym.utils.predictor_backend_utils import get_predictor_target


def _optional_path(value):
    if value is None:
        return None
    return Path(value)


def _get_log_level(value):
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        normalized = value.upper()
        if hasattr(logging, normalized):
            return getattr(logging, normalized)
    return logging.INFO


def main():
    from mqt.predictor.rl import Predictor as RL_Predictor
    from mqt.predictor.rl.helper import get_path_trained_model

    fom = Configuration.options["predictor"]["figure_of_merit"]
    print(f"Training Predictor with figure of merit: {fom}")

    device_name = Configuration.options["predictor"]["device_name"]
    print(f"Training Predictor for device: {device_name}")
    if device_name is None:
        raise ValueError(
            "train_predictor.py trains a fixed-device RL model. "
            "Set [predictor].device_name in default.conf first."
        )

    target_device = get_predictor_target(device_name)
    training_circuits_dir = Configuration.options["predictor"].get(
        "training_circuits_dir"
    )
    timesteps = Configuration.options["predictor"].get("training_timesteps", 1000)
    test_mode = Configuration.options["predictor"].get(
        "training_test_mode", timesteps < 2048
    )
    logger_level = _get_log_level(
        Configuration.options["predictor"].get("training_logger_level", "INFO")
    )
    model_path = (
        get_path_trained_model() / f"model_{fom}_{target_device.description}.zip"
    )

    print(f"Training timesteps: {timesteps}")
    print(f"Training test mode: {test_mode}")
    print(f"Model will be saved to: {model_path}")

    rl_pred = RL_Predictor(
        figure_of_merit=fom,
        device=target_device,
        path_training_circuits=_optional_path(training_circuits_dir),
        logger_level=logger_level,
    )
    rl_pred.train_model(timesteps=timesteps, test=test_mode)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Predictor training finished without writing the model file: {model_path}"
        )

    print(f"Predictor training complete. Saved model to: {model_path}")


if __name__ == "__main__":
    main()
