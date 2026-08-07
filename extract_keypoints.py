#!/usr/bin/env python3
"""Extract model/keypoints_model.json from a GLB without Blender."""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

from common import DEFAULT_KEYPOINTS_PATH, EXPECTED_KEYPOINT_NAMES, REPO_ROOT


def _read_glb(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    if data[:4] != b"glTF":
        raise SystemExit(f"Not a GLB file: {path}")
    length = struct.unpack_from("<I", data, 8)[0]
    offset = 12
    json_chunk = None
    bin_chunk = None
    while offset < length:
        chunk_len = struct.unpack_from("<I", data, offset)[0]
        chunk_type = data[offset + 4 : offset + 8]
        chunk = data[offset + 8 : offset + 8 + chunk_len]
        if chunk_type == b"JSON":
            json_chunk = chunk
        elif chunk_type == b"BIN\x00":
            bin_chunk = chunk
        offset += 8 + chunk_len
    if json_chunk is None or bin_chunk is None:
        raise SystemExit(f"GLB missing JSON or BIN chunk: {path}")
    return json.loads(json_chunk), bin_chunk


def _mat_identity() -> list[list[float]]:
    return [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


def _mat_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [
        [sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)]
        for i in range(4)
    ]


def _mat_inv(m: list[list[float]]) -> list[list[float]]:
    a = [row[:] for row in m]
    inv = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    for col in range(4):
        pivot = col
        while pivot < 4 and abs(a[pivot][col]) < 1e-12:
            pivot += 1
        if pivot == 4:
            raise SystemExit("Singular transform in GLB scene graph")
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            inv[col], inv[pivot] = inv[pivot], inv[col]
        div = a[col][col]
        a[col] = [value / div for value in a[col]]
        inv[col] = [value / div for value in inv[col]]
        for row in range(4):
            if row == col:
                continue
            factor = a[row][col]
            a[row] = [a[row][c] - factor * a[col][c] for c in range(4)]
            inv[row] = [inv[row][c] - factor * inv[col][c] for c in range(4)]
    return inv


def _local_matrix(node: dict) -> list[list[float]]:
    matrix = _mat_identity()
    if "matrix" in node:
        flat = node["matrix"]
        return [list(flat[i : i + 4]) for i in range(0, 16, 4)]
    if "scale" in node:
        sx, sy, sz = node["scale"]
        matrix = _mat_mul(matrix, [[sx, 0, 0, 0], [0, sy, 0, 0], [0, 0, sz, 0], [0, 0, 0, 1]])
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        matrix = _mat_mul(
            matrix,
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 0],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 0],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y), 0],
                [0, 0, 0, 1],
            ],
        )
    if "translation" in node:
        tx, ty, tz = node["translation"]
        matrix = _mat_mul(matrix, [[1, 0, 0, tx], [0, 1, 0, ty], [0, 0, 1, tz], [0, 0, 0, 1]])
    return matrix


def _transform_point(matrix: list[list[float]], point: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z = point
    vec = [x, y, z, 1.0]
    return tuple(sum(matrix[row][col] * vec[col] for col in range(4)) for row in range(3))


def _read_positions(gltf: dict, bin_chunk: bytes, accessor_index: int) -> list[tuple[float, float, float]]:
    accessor = gltf["accessors"][accessor_index]
    if accessor["type"] != "VEC3" or accessor["componentType"] != 5126:
        raise SystemExit(f"Unsupported POSITION accessor {accessor_index}")
    view = gltf["bufferViews"][accessor["bufferView"]]
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    stride = view.get("byteStride", 12)
    return [
        struct.unpack_from("<fff", bin_chunk, start + index * stride)
        for index in range(accessor["count"])
    ]


def extract_keypoints_from_glb(model_path: Path) -> dict:
    gltf, bin_chunk = _read_glb(model_path)
    nodes = gltf.get("nodes", [])
    if not nodes:
        raise SystemExit(f"GLB has no nodes: {model_path}")

    parents: dict[int, int] = {}
    for parent_index, node in enumerate(nodes):
        for child in node.get("children", []):
            parents[child] = parent_index

    scene_nodes = gltf["scenes"][gltf.get("scene", 0)]["nodes"]
    root_index = scene_nodes[0]

    def world_matrix(node_index: int) -> list[list[float]]:
        matrix = _local_matrix(nodes[node_index])
        parent = parents.get(node_index)
        if parent is None:
            return matrix
        return _mat_mul(world_matrix(parent), matrix)

    root_world = world_matrix(root_index)
    root_inv = _mat_inv(root_world)

    local_vertices: list[tuple[float, float, float]] = []
    for node_index, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        mesh = gltf["meshes"][node["mesh"]]
        node_world = world_matrix(node_index)
        for primitive in mesh["primitives"]:
            positions = _read_positions(gltf, bin_chunk, primitive["attributes"]["POSITION"])
            for position in positions:
                world = _transform_point(node_world, position)
                local_vertices.append(_transform_point(root_inv, world))

    if not local_vertices:
        raise SystemExit(f"No mesh vertices found in GLB: {model_path}")

    xs = [v[0] for v in local_vertices]
    ys = [v[1] for v in local_vertices]
    zs = [v[2] for v in local_vertices]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)
    max_y = ymax
    positions = {
        "top_left": [xmin, max_y, max_z],
        "top_right": [xmax, max_y, max_z],
        "bottom_right": [xmax, max_y, min_z],
        "bottom_left": [xmin, max_y, min_z],
    }
    return {
        "keypoints": [
            {"name": name, "position": positions[name]}
            for name in EXPECTED_KEYPOINT_NAMES
        ]
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=REPO_ROOT / "model" / "remote.glb",
        help="Input GLB model path",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_KEYPOINTS_PATH,
        help="Output keypoints JSON path",
    )
    args = parser.parse_args(argv)
    payload = extract_keypoints_from_glb(args.model.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
