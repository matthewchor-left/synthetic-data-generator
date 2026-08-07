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
    FRONT_AXIS,
    is_readable_background,
    alpha_mask_bbox,
    bbox_to_yolo,
    composite_rgba_over_rgb,
    direction_toward_camera,
    dot,
    format_yolo_pose_label,
    load_keypoints,
    list_backgrounds,
    orientation_toward_camera,
    output_has_generated_data,
    quat_rotate_vector,
    validate_generation_args,
    write_data_yaml,
)
from extract_keypoints import extract_keypoints_from_glb


REPO_ROOT = Path(__file__).resolve().parent


def check_syntax() -> None:
    py_compile.compile(REPO_ROOT / "common.py", doraise=True)
    py_compile.compile(REPO_ROOT / "extract_keypoints.py", doraise=True)
    py_compile.compile(REPO_ROOT / "generate.py", doraise=True)


def check_keypoints_file() -> None:
    keypoints_path = REPO_ROOT / "model" / "keypoints_model.json"
    keypoints = load_keypoints(keypoints_path)
    assert len(keypoints) == 4
    extracted = extract_keypoints_from_glb(REPO_ROOT / "model" / "remote.glb")
    assert extracted == {"keypoints": keypoints}


def check_orientation_toward_camera() -> None:
    rng = random.Random(0)
    camera_pos = (0.0, 0.0, 0.0)
    for object_pos in (
        (0.0, 0.0, -1.0),
        (0.2, -0.1, -1.5),
        (-0.3, 0.4, -2.0),
    ):
        to_camera = direction_toward_camera(object_pos, camera_pos)
        quat = orientation_toward_camera(object_pos, camera_pos, rng)
        world_front = quat_rotate_vector(quat, FRONT_AXIS)
        assert dot(world_front, to_camera) >= 1.0 - 1e-5
        assert math.isclose(sum(component * component for component in quat), 1.0, rel_tol=1e-5)


def check_background_filtering() -> None:
    assert is_readable_background(REPO_ROOT / "model" / "remote.glb") is False
    bad = REPO_ROOT / "bg" / "winecellar" / "Img5_gif.jpg"
    if bad.is_file():
        assert is_readable_background(bad) is False
    backgrounds = list_backgrounds(REPO_ROOT / "bg")
    assert backgrounds
    assert bad not in backgrounds


def check_alpha_bbox_and_labels() -> None:
    rgba = [
        1.0, 0.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 1.0,
        0.0, 0.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 1.0,
    ]
    bbox = alpha_mask_bbox(rgba, 2, 2)
    assert bbox == (1.0, 0.0, 2.0, 2.0)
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


def check_output_safety_and_yaml() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        output_dir = Path(tmp)
        validate_generation_args(
            count=1,
            val_fraction=0.2,
            scale_min=0.1,
            scale_max=0.4,
            model_path=REPO_ROOT / "model" / "remote.glb",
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
                model_path=REPO_ROOT / "model" / "remote.glb",
                output_dir=output_dir,
                overwrite=False,
            )
        except SystemExit:
            pass
        else:
            raise AssertionError("expected overwrite guard to fail")
        write_data_yaml(output_dir, 4)
        yaml_text = (output_dir / "data.yaml").read_text(encoding="utf-8")
        assert "names:" in yaml_text
        assert "kpt_shape: [4, 3]" in yaml_text


def main() -> int:
    check_syntax()
    check_keypoints_file()
    check_orientation_toward_camera()
    check_background_filtering()
    check_alpha_bbox_and_labels()
    check_output_safety_and_yaml()
    print("check.py: all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
