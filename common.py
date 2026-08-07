"""Pure-Python helpers shared by generate.py and check.py."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_BG_DIR = REPO_ROOT / "bg"
DEFAULT_MODEL_PATH = REPO_ROOT / "model" / "remote.glb"
DEFAULT_KEYPOINTS_PATH = REPO_ROOT / "model" / "keypoints_model.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "output"

EXPECTED_KEYPOINT_NAMES = (
    "top_left",
    "top_right",
    "bottom_right",
    "bottom_left",
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def is_readable_background(path: Path) -> bool:
    try:
        header = path.read_bytes()[:12]
    except OSError:
        return False
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return header.startswith(b"\xff\xd8\xff")
    if suffix == ".png":
        return header.startswith(b"\x89PNG\r\n\x1a\n")
    return False


def list_backgrounds(bg_dir: Path) -> list[Path]:
    if not bg_dir.is_dir():
        raise SystemExit(f"Background directory not found: {bg_dir}")
    paths = sorted(
        p
        for p in bg_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_SUFFIXES
        and is_readable_background(p)
    )
    if not paths:
        raise SystemExit(f"No background images found under: {bg_dir}")
    return paths


def load_keypoints(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"Keypoint config not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON in keypoint config {path}: {exc}") from exc
    if not isinstance(data, dict) or "keypoints" not in data:
        raise SystemExit(
            f"Keypoint config must be an object with a 'keypoints' list: {path}"
        )
    keypoints = data["keypoints"]
    if not isinstance(keypoints, list) or not keypoints:
        raise SystemExit(f"Keypoint config 'keypoints' must be a non-empty list: {path}")
    names: list[str] = []
    positions: list[tuple[float, float, float]] = []
    for index, item in enumerate(keypoints):
        if not isinstance(item, dict):
            raise SystemExit(f"Keypoint #{index} must be an object in {path}")
        name = item.get("name")
        position = item.get("position")
        if not isinstance(name, str) or not name:
            raise SystemExit(f"Keypoint #{index} needs a non-empty string name in {path}")
        if (
            not isinstance(position, list)
            or len(position) != 3
            or not all(isinstance(v, (int, float)) for v in position)
        ):
            raise SystemExit(
                f"Keypoint '{name}' position must be a length-3 numeric list in {path}"
            )
        names.append(name)
        positions.append((float(position[0]), float(position[1]), float(position[2])))
    if names != list(EXPECTED_KEYPOINT_NAMES):
        raise SystemExit(
            "Keypoint names must appear in order "
            f"{list(EXPECTED_KEYPOINT_NAMES)}; got {names} in {path}"
        )
    return [
        {"name": name, "position": [x, y, z]}
        for name, (x, y, z) in zip(names, positions, strict=True)
    ]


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


def validate_generation_args(
    *,
    count: int,
    val_fraction: float,
    scale_min: float,
    scale_max: float,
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


FRONT_AXIS = (0.0, 1.0, 0.0)  # Blender local +Y (green arrow)


def direction_toward_camera(
    object_position: Sequence[float],
    camera_position: Sequence[float],
) -> tuple[float, float, float]:
    return normalize(
        (
            camera_position[0] - object_position[0],
            camera_position[1] - object_position[1],
            camera_position[2] - object_position[2],
        )
    )


def rotation_from_y_to_direction(direction: Sequence[float]) -> tuple[float, float, float, float]:
    """Quaternion mapping local +Y to direction."""
    target = normalize(direction)
    y_axis = FRONT_AXIS
    axis = cross(y_axis, target)
    axis_len = math.sqrt(dot(axis, axis))
    if axis_len <= 1e-12:
        if target[1] >= 0.0:
            return (0.0, 0.0, 0.0, 1.0)
        return (1.0, 0.0, 0.0, 0.0)
    axis = (axis[0] / axis_len, axis[1] / axis_len, axis[2] / axis_len)
    angle = math.atan2(axis_len, dot(y_axis, target))
    half = angle * 0.5
    s = math.sin(half)
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(half))


def quaternion_multiply(
    a: Sequence[float],
    b: Sequence[float],
) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def orientation_toward_camera(
    object_position: Sequence[float],
    camera_position: Sequence[float],
    rng: random.Random,
) -> tuple[float, float, float, float]:
    """Quaternion mapping local +Y toward the camera, with random roll about +Y."""
    base = rotation_from_y_to_direction(
        direction_toward_camera(object_position, camera_position)
    )
    roll = 2.0 * math.pi * rng.random()
    half = roll * 0.5
    roll_q = (0.0, math.sin(half), 0.0, math.cos(half))
    return quaternion_multiply(base, roll_q)


def quat_rotate_vector(
    quat: Sequence[float],
    vec: Sequence[float],
) -> tuple[float, float, float]:
    qx, qy, qz, qw = quat
    vx, vy, vz = vec
    ix = qw * vx + qy * vz - qz * vy
    iy = qw * vy + qz * vx - qx * vz
    iz = qw * vz + qx * vy - qy * vx
    iw = -qx * vx - qy * vy - qz * vz
    return (
        ix * qw + iw * -qx + iy * -qz - iz * -qy,
        iy * qw + iw * -qy + iz * -qx - ix * -qz,
        iz * qw + iw * -qz + ix * -qy - iy * -qx,
    )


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
    return (min_x, min_y, max_x + 1, max_y + 1)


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
        "  0: remote",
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
