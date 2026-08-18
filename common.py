"""Pure-Python helpers shared by generate.py and check.py."""

from __future__ import annotations

import json
import math
import random
import struct
from pathlib import Path
from typing import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_BG_DIR = REPO_ROOT / "bg"
DEFAULT_MODEL_PATH = REPO_ROOT / "model" / "nexplayground.glb"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "output"
NEXPLAYGROUND_CLASS_NAME = "nexplayground"

NEXPLAYGROUND_LANDMARK_NAMES = (
    "back-center",
    "back-left-center",
    "back-right-center",
    "front-center",
    "front-left-center",
    "front-right-center",
    "left-center",
    "right-center",
    "top-back-center",
    "top-back-left",
    "top-back-right",
    "top-center",
    "top-front-center",
    "top-front-left",
    "top-front-right",
    "top-left-center",
    "top-right-center",
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def load_landmark_names_from_glb(path: Path) -> list[str]:
    if not path.is_file():
        raise SystemExit(f"Model file not found: {path}")
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise SystemExit(f"Invalid GLB header: {path}")
    json_length = struct.unpack_from("<I", raw, 12)[0]
    json_start = 20
    json_end = json_start + json_length
    try:
        gltf = json.loads(raw[json_start:json_end])
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid GLB JSON chunk in {path}: {exc}") from exc
    names: list[str] = []
    for node in gltf.get("nodes", []):
        if not isinstance(node, dict):
            continue
        if any(key in node for key in ("mesh", "camera", "skin")):
            continue
        name = node.get("name")
        if isinstance(name, str) and name:
            names.append(name)
    return sorted(names)


def list_backgrounds(bg_dir: Path) -> list[Path]:
    if not bg_dir.is_dir():
        raise SystemExit(f"Background directory not found: {bg_dir}")
    paths = sorted(
        p
        for p in bg_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise SystemExit(f"No background images found under: {bg_dir}")
    return paths


def output_has_generated_data(output_dir: Path) -> bool:
    markers = [
        output_dir / "images" / "train",
        output_dir / "images" / "val",
        output_dir / "labels" / "train",
        output_dir / "labels" / "val",
        output_dir / "data.yaml",
    ]
    for marker in markers:
        if marker.is_file():
            return True
        if marker.is_dir() and any(marker.iterdir()):
            return True
    return False


def validate_lighting_args(
    *,
    light_energy_min: float,
    light_energy_max: float,
    exposure_min: float,
    exposure_max: float,
    light_temperature_min: float,
    light_temperature_max: float,
) -> None:
    for flag, value in (
        ("light-energy-min", light_energy_min),
        ("light-energy-max", light_energy_max),
        ("exposure-min", exposure_min),
        ("exposure-max", exposure_max),
        ("light-temperature-min", light_temperature_min),
        ("light-temperature-max", light_temperature_max),
    ):
        if not math.isfinite(value):
            raise SystemExit(f"--{flag} must be a finite number")
    if light_energy_min < 0.0 or light_energy_max < 0.0:
        raise SystemExit("--light-energy-min and --light-energy-max must be nonnegative")
    if light_energy_min > light_energy_max:
        raise SystemExit("--light-energy-min must be <= --light-energy-max")
    if exposure_min > exposure_max:
        raise SystemExit("--exposure-min must be <= --exposure-max")
    if not (800.0 <= light_temperature_min <= light_temperature_max <= 20000.0):
        raise SystemExit(
            "--light-temperature-min and --light-temperature-max must satisfy "
            "800 <= min <= max <= 20000"
        )


def validate_generation_args(
    *,
    count: int,
    val_fraction: float,
    scale_min: float,
    scale_max: float,
    light_energy_min: float,
    light_energy_max: float,
    exposure_min: float,
    exposure_max: float,
    light_temperature_min: float,
    light_temperature_max: float,
    model_path: Path,
    output_dir: Path,
    overwrite: bool,
) -> None:
    if count <= 0:
        raise SystemExit("--count must be a positive integer")
    if not (0.0 <= val_fraction < 1.0):
        raise SystemExit("--val-fraction must be in [0, 1)")
    if scale_min <= 0 or scale_max <= 0 or scale_min > scale_max:
        raise SystemExit("--scale-min and --scale-max must be positive with min <= max")
    validate_lighting_args(
        light_energy_min=light_energy_min,
        light_energy_max=light_energy_max,
        exposure_min=exposure_min,
        exposure_max=exposure_max,
        light_temperature_min=light_temperature_min,
        light_temperature_max=light_temperature_max,
    )
    if not model_path.is_file():
        raise SystemExit(f"Model file not found: {model_path}")
    if output_has_generated_data(output_dir) and not overwrite:
        raise SystemExit(
            f"Output directory already contains generated data: {output_dir}\n"
            "Pass --overwrite to replace it."
        )


def normalize(vec: Sequence[float]) -> tuple[float, float, float]:
    x, y, z = vec
    length = math.sqrt(x * x + y * y + z * z)
    if length <= 1e-12:
        raise ValueError("Cannot normalize zero-length vector")
    return (x / length, y / length, z / length)


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def sample_uniform_direction(rng: random.Random) -> tuple[float, float, float]:
    """Sample a unit direction uniformly on the sphere."""
    z = 2.0 * rng.random() - 1.0
    t = 2.0 * math.pi * rng.random()
    radius = math.sqrt(max(0.0, 1.0 - z * z))
    return (radius * math.cos(t), radius * math.sin(t), z)


def sample_uniform_orientation(rng: random.Random) -> tuple[float, float, float, float]:
    """Sample a unit quaternion uniformly on SO(3) (Shoemake's method)."""
    u1, u2, u3 = rng.random(), rng.random(), rng.random()
    sqrt_u1 = math.sqrt(u1)
    sqrt_1_minus_u1 = math.sqrt(1.0 - u1)
    return (
        sqrt_1_minus_u1 * math.sin(2.0 * math.pi * u2),
        sqrt_1_minus_u1 * math.cos(2.0 * math.pi * u2),
        sqrt_u1 * math.sin(2.0 * math.pi * u3),
        sqrt_u1 * math.cos(2.0 * math.pi * u3),
    )


def rotation_from_axis_to_direction(
    axis: Sequence[float],
    direction: Sequence[float],
) -> tuple[float, float, float, float]:
    target = normalize(direction)
    axis_n = normalize(axis)
    rot_axis = cross(axis_n, target)
    axis_len = math.sqrt(dot(rot_axis, rot_axis))
    if axis_len <= 1e-12:
        if dot(axis_n, target) >= 0.0:
            return (0.0, 0.0, 0.0, 1.0)
        helper = (1.0, 0.0, 0.0) if abs(axis_n[0]) < 0.9 else (0.0, 1.0, 0.0)
        rot_axis = normalize(cross(axis_n, helper))
        return (rot_axis[0], rot_axis[1], rot_axis[2], 0.0)
    rot_axis = (rot_axis[0] / axis_len, rot_axis[1] / axis_len, rot_axis[2] / axis_len)
    angle = math.atan2(axis_len, dot(axis_n, target))
    half = angle * 0.5
    s = math.sin(half)
    return (rot_axis[0] * s, rot_axis[1] * s, rot_axis[2] * s, math.cos(half))


def rotation_from_neg_z_to_direction(direction: Sequence[float]) -> tuple[float, float, float, float]:
    """Quaternion mapping local -Z to direction (Blender SUN ray direction)."""
    return rotation_from_axis_to_direction((0.0, 0.0, -1.0), direction)


def alpha_mask_bbox(
    rgba: Sequence[float],
    width: int,
    height: int,
    *,
    alpha_threshold: float = 0.01,
) -> tuple[float, float, float, float] | None:
    min_x = width
    min_y = height
    max_x = -1
    max_y = -1
    for y in range(height):
        row = y * width
        for x in range(width):
            alpha = rgba[(row + x) * 4 + 3]
            if alpha > alpha_threshold:
                min_x = min(min_x, x)
                min_y = min(min_y, y)
                max_x = max(max_x, x)
                max_y = max(max_y, y)
    if max_x < 0:
        return None
    # Blender image buffers are bottom-up; YOLO/image coordinates are top-down.
    return (min_x, height - (max_y + 1), max_x + 1, height - min_y)


def bbox_to_yolo(
    bbox: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = bbox
    width = max(0.0, x1 - x0)
    height = max(0.0, y1 - y0)
    x_center = x0 + width * 0.5
    y_center = y0 + height * 0.5
    return (
        x_center / image_width,
        y_center / image_height,
        width / image_width,
        height / image_height,
    )


def format_yolo_pose_label(
    class_id: int,
    bbox_norm: tuple[float, float, float, float],
    keypoints_norm: Iterable[tuple[float, float, int]],
) -> str:
    parts = [str(class_id), *(f"{v:.6f}" for v in bbox_norm)]
    for x, y, visibility in keypoints_norm:
        parts.extend((f"{x:.6f}", f"{y:.6f}", str(visibility)))
    return " ".join(parts)


def write_data_yaml(output_dir: Path, keypoint_count: int) -> None:
    yaml_path = output_dir / "data.yaml"
    lines = [
        f"path: {output_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "names:",
        f"  0: {NEXPLAYGROUND_CLASS_NAME}",
        f"kpt_shape: [{keypoint_count}, 3]",
    ]
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def composite_rgba_over_rgb(
    background_rgb: Sequence[float],
    foreground_rgba: Sequence[float],
    width: int,
    height: int,
) -> list[float]:
    if len(background_rgb) != width * height * 3:
        raise ValueError("background_rgb has unexpected length")
    if len(foreground_rgba) != width * height * 4:
        raise ValueError("foreground_rgba has unexpected length")
    out: list[float] = []
    for i in range(width * height):
        bg_i = i * 3
        fg_i = i * 4
        alpha = foreground_rgba[fg_i + 3]
        inv = 1.0 - alpha
        out.extend(
            [
                foreground_rgba[fg_i] * alpha + background_rgb[bg_i] * inv,
                foreground_rgba[fg_i + 1] * alpha + background_rgb[bg_i + 1] * inv,
                foreground_rgba[fg_i + 2] * alpha + background_rgb[bg_i + 2] * inv,
            ]
        )
    return out


def mix_rgba(
    a: Sequence[float],
    b: Sequence[float],
    width: int,
    height: int,
    *,
    fraction: float = 0.5,
) -> list[float]:
    expected = width * height * 4
    if len(a) != expected or len(b) != expected:
        raise ValueError("rgba buffers have unexpected length")
    inv = 1.0 - fraction
    return [a[i] * fraction + b[i] * inv for i in range(expected)]
