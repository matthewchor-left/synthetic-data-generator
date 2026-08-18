#!/usr/bin/env python3
"""Visualize the nexplayground GLB origin axes and GLB landmarks in Blender.

Uses the same import path as generate.py.
Blender axis colors: X red, Y green, Z blue.

Example:
  blender --python visualize_model.py
  blender --background --python visualize_model.py -- --output model/viz.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import bpy
from mathutils import Vector

from common import DEFAULT_MODEL_PATH
from generate import import_model, reset_scene


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional PNG render path",
    )
    parser.add_argument(
        "--save-blend",
        type=Path,
        default=None,
        help="Optional .blend file path for interactive inspection",
    )
    parser.add_argument(
        "--axis-length",
        type=float,
        default=None,
        help="Origin axis arrow length in object-local units (auto if omitted)",
    )
    return parser.parse_args(argv)


def world_center_and_extent(obj: bpy.types.Object) -> tuple[Vector, float]:
    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    center = sum(corners, Vector()) / len(corners)
    xs = [corner.x for corner in corners]
    ys = [corner.y for corner in corners]
    zs = [corner.z for corner in corners]
    extent = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))
    return center, extent


def setup_scene_for_render() -> None:
    scene = bpy.context.scene
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes.get("Background")
    if background is not None:
        background.inputs["Color"].default_value = (0.18, 0.18, 0.2, 1.0)
        background.inputs["Strength"].default_value = 1.0
    scene.render.film_transparent = False


def make_emission_material(name: str, color: tuple[float, float, float, float]) -> bpy.types.Material:
    material = bpy.data.materials.new(name=name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = color
    emission.inputs["Strength"].default_value = 1.0
    links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material


def parent_to_mesh(mesh: bpy.types.Object, obj: bpy.types.Object) -> None:
    obj.parent = mesh
    obj.matrix_parent_inverse = mesh.matrix_world.inverted()


def set_local_location(obj: bpy.types.Object, local: Vector) -> None:
    obj.location = local
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)


def add_origin_axes(mesh: bpy.types.Object, length: float) -> bpy.types.Object:
    bpy.ops.object.empty_add(type="ARROWS", align="WORLD", location=mesh.location)
    axes = bpy.context.active_object
    axes.name = "origin_axes"
    axes.empty_display_size = length
    parent_to_mesh(mesh, axes)
    set_local_location(axes, Vector((0.0, 0.0, 0.0)))
    return axes


def add_landmark_markers(
    mesh: bpy.types.Object,
    landmarks: list[bpy.types.Object],
    radius: float,
) -> list[bpy.types.Object]:
    colors = (
        (1.0, 0.2, 0.2, 1.0),
        (1.0, 0.8, 0.1, 1.0),
        (0.2, 0.8, 1.0, 1.0),
        (0.8, 0.2, 1.0, 1.0),
        (0.4, 1.0, 0.4, 1.0),
    )
    markers: list[bpy.types.Object] = []
    for index, landmark in enumerate(landmarks):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=mesh.location)
        marker = bpy.context.active_object
        marker.name = f"viz_{landmark.name}"
        marker.data.materials.append(
            make_emission_material(f"viz_{landmark.name}_mat", colors[index % len(colors)])
        )
        parent_to_mesh(mesh, marker)
        set_local_location(marker, landmark.matrix_local.translation.copy())
        markers.append(marker)
    return markers


def add_generator_camera_marker(length: float) -> bpy.types.Object:
    bpy.ops.object.empty_add(type="SINGLE_ARROW", align="WORLD", location=(0.0, 0.0, 0.0))
    marker = bpy.context.active_object
    marker.name = "generator_camera"
    marker.empty_display_size = length
    marker.rotation_euler = (0.0, 0.0, 0.0)
    return marker


def setup_view_camera(mesh: bpy.types.Object) -> bpy.types.Object:
    camera_data = bpy.data.cameras.new("ViewCamera")
    camera = bpy.data.objects.new("ViewCamera", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    bpy.context.scene.camera = camera

    center, extent = world_center_and_extent(mesh)
    camera.location = center + Vector((extent * 1.6, -extent * 1.8, extent * 1.1))
    direction = center - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return camera


def render_png(path: Path) -> None:
    scene = bpy.context.scene
    setup_scene_for_render()
    for engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "CYCLES"):
        try:
            scene.render.engine = engine
            break
        except TypeError:
            continue
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = str(path.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.render.render(write_still=True)


def print_coordinate_report(mesh: bpy.types.Object, landmarks: list[bpy.types.Object]) -> None:
    print("=== Coordinate report (matches generate.py conventions) ===")
    print(f"nexplayground.location (world): {tuple(mesh.location)}")
    print(f"nexplayground.rotation_quaternion (w,x,y,z): {tuple(mesh.rotation_quaternion)}")
    print("generator camera forward (world): (0.0, 0.0, -1.0)")
    print("landmarks (object-local -> world), alphabetical order:")
    for landmark in landmarks:
        local = landmark.matrix_local.translation
        world = landmark.matrix_world.translation
        print(f"  {landmark.name}: local={tuple(local)} world={tuple(world)}")


def main(argv: list[str]) -> int:
    args = parse_args(argv)

    reset_scene()
    imported = import_model(args.model.resolve())
    mesh = imported.mesh
    landmarks = imported.landmarks
    _, extent = world_center_and_extent(mesh)
    axis_length = args.axis_length if args.axis_length is not None else extent * 0.35
    marker_radius = extent * 0.003

    add_origin_axes(mesh, axis_length)
    add_landmark_markers(mesh, landmarks, marker_radius)
    add_generator_camera_marker(axis_length * 0.8)

    setup_view_camera(mesh)
    print_coordinate_report(mesh, landmarks)

    if args.save_blend is not None:
        args.save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.save_blend.resolve()))
        print(f"Saved blend file: {args.save_blend.resolve()}")

    if args.output is not None:
        render_png(args.output)
        print(f"Saved render: {args.output.resolve()}")

    if args.output is None and args.save_blend is None:
        print("Open the Blender UI to inspect origin_axes (RGB) and viz_* landmark spheres.")
        print("Re-run with --save-blend or --output to export a file from background mode.")
    return 0


if __name__ == "__main__":
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    raise SystemExit(main(argv))
