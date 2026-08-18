#!/usr/bin/env python3
"""Stdlib-only checks for the synthetic data generator."""

from __future__ import annotations

import math
import py_compile
import random
import sys
import tempfile
from pathlib import Path

from common import (
    NEXPLAYGROUND_CLASS_NAME,
    NEXPLAYGROUND_LANDMARK_NAMES,
    alpha_mask_bbox,
    bbox_to_yolo,
    composite_rgba_over_rgb,
    format_yolo_pose_label,
    mix_rgba,
    load_landmark_names_from_glb,
    output_has_generated_data,
    rotation_from_neg_z_to_direction,
    sample_uniform_direction,
    sample_uniform_orientation,
    validate_generation_args,
    validate_lighting_args,
    write_data_yaml,
)
REPO_ROOT = Path(__file__).resolve().parent


def check_syntax() -> None:
    py_compile.compile(REPO_ROOT / "common.py", doraise=True)
    py_compile.compile(REPO_ROOT / "generate.py", doraise=True)
    py_compile.compile(REPO_ROOT / "vis_labels.py", doraise=True)


def check_landmarks_from_glb() -> None:
    model_path = REPO_ROOT / "model" / "nexplayground.glb"
    names = load_landmark_names_from_glb(model_path)
    assert names == list(NEXPLAYGROUND_LANDMARK_NAMES)
    assert len(names) == 17


def check_uniform_sampling() -> None:
    rng = random.Random(0)
    for _ in range(200):
        direction = sample_uniform_direction(rng)
        length = math.sqrt(sum(component * component for component in direction))
        assert math.isclose(length, 1.0, rel_tol=1e-5)
        quat = sample_uniform_orientation(rng)
        assert math.isclose(sum(component * component for component in quat), 1.0, rel_tol=1e-5)
        ray_quat = rotation_from_neg_z_to_direction(direction)
        assert math.isclose(sum(component * component for component in ray_quat), 1.0, rel_tol=1e-5)


def check_alpha_bbox_and_labels() -> None:
    rgba = [
        1.0, 0.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 1.0,
        0.0, 0.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 0.0,
    ]
    bbox = alpha_mask_bbox(rgba, 2, 2)
    assert bbox == (1.0, 1.0, 2.0, 2.0)
    bbox_norm = bbox_to_yolo(bbox, 2, 2)
    label = format_yolo_pose_label(
        0,
        bbox_norm,
        [(0.25, 0.25, 2), (0.75, 0.25, 2), (0.75, 0.75, 2), (0.25, 0.75, 2)],
    )
    parts = label.split()
    assert parts[0] == "0"
    assert len(parts) == 5 + 4 * 3

    background = [0.0, 0.0, 0.0] * 4
    composite = composite_rgba_over_rgb(background, rgba, 2, 2)
    assert len(composite) == 12
    assert composite[3] == 1.0

    mixed = mix_rgba(rgba, rgba, 2, 2)
    assert mixed == rgba
    half = mix_rgba(
        [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        2,
        2,
    )
    assert math.isclose(half[0], 0.5) and math.isclose(half[2], 0.5) and math.isclose(half[3], 1.0)


def check_lighting_sampling_and_validation() -> None:
    validate_lighting_args(
        light_energy_min=0.5,
        light_energy_max=3.0,
        exposure_min=-1.0,
        exposure_max=1.0,
        light_temperature_min=3000.0,
        light_temperature_max=7500.0,
    )
    for kwargs, message in (
        (
            {
                "light_energy_min": 0.5,
                "light_energy_max": 3.0,
                "exposure_min": float("nan"),
                "exposure_max": 1.0,
                "light_temperature_min": 3000.0,
                "light_temperature_max": 7500.0,
            },
            "exposure-min",
        ),
        (
            {
                "light_energy_min": -0.1,
                "light_energy_max": 3.0,
                "exposure_min": -1.0,
                "exposure_max": 1.0,
                "light_temperature_min": 3000.0,
                "light_temperature_max": 7500.0,
            },
            "nonnegative",
        ),
        (
            {
                "light_energy_min": 3.0,
                "light_energy_max": 0.5,
                "exposure_min": -1.0,
                "exposure_max": 1.0,
                "light_temperature_min": 3000.0,
                "light_temperature_max": 7500.0,
            },
            "light-energy-min",
        ),
        (
            {
                "light_energy_min": 0.5,
                "light_energy_max": 3.0,
                "exposure_min": 1.0,
                "exposure_max": -1.0,
                "light_temperature_min": 3000.0,
                "light_temperature_max": 7500.0,
            },
            "exposure-min",
        ),
        (
            {
                "light_energy_min": 0.5,
                "light_energy_max": 3.0,
                "exposure_min": -1.0,
                "exposure_max": 1.0,
                "light_temperature_min": 7500.0,
                "light_temperature_max": 3000.0,
            },
            "light-temperature-min",
        ),
    ):
        try:
            validate_lighting_args(**kwargs)
        except SystemExit as exc:
            assert message in str(exc)
        else:
            raise AssertionError(f"expected lighting validation to fail for {message}")


def check_output_safety_and_yaml() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        output_dir = Path(tmp)
        validate_generation_args(
            count=1,
            val_fraction=0.2,
            scale_min=0.1,
            scale_max=0.4,
            light_energy_min=0.5,
            light_energy_max=3.0,
            exposure_min=-1.0,
            exposure_max=1.0,
            light_temperature_min=3000.0,
            light_temperature_max=7500.0,
            model_path=REPO_ROOT / "model" / "nexplayground.glb",
            output_dir=output_dir,
            overwrite=False,
        )
        (output_dir / "images" / "train").mkdir(parents=True)
        (output_dir / "images" / "train" / "000000.jpg").write_bytes(b"jpeg")
        assert output_has_generated_data(output_dir)
        try:
            validate_generation_args(
                count=1,
                val_fraction=0.2,
                scale_min=0.1,
                scale_max=0.4,
                light_energy_min=0.5,
                light_energy_max=3.0,
                exposure_min=-1.0,
                exposure_max=1.0,
                light_temperature_min=3000.0,
                light_temperature_max=7500.0,
                model_path=REPO_ROOT / "model" / "nexplayground.glb",
                output_dir=output_dir,
                overwrite=False,
            )
        except SystemExit:
            pass
        else:
            raise AssertionError("expected overwrite guard to fail")
        write_data_yaml(output_dir, len(NEXPLAYGROUND_LANDMARK_NAMES))
        yaml_text = (output_dir / "data.yaml").read_text(encoding="utf-8")
        assert "names:" in yaml_text
        assert f"0: {NEXPLAYGROUND_CLASS_NAME}" in yaml_text
        assert f"kpt_shape: [{len(NEXPLAYGROUND_LANDMARK_NAMES)}, 3]" in yaml_text


def main() -> int:
    check_syntax()
    check_landmarks_from_glb()
    check_uniform_sampling()
    check_lighting_sampling_and_validation()
    check_alpha_bbox_and_labels()
    check_output_safety_and_yaml()
    print("check.py: all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
