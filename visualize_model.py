#!/usr/bin/env python3
"""Visualize the remote GLB origin axes and configured keypoints in Blender.

Uses the same import path and object-local coordinates as generate.py.
Blender axis colors: X red, Y green, Z blue. The object front normal is local +Y (green).

Example:
  blender --python visualize_model.py
  blender --background --python visualize_model.py -- --output model/viz.png
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import bpy
from mathutils import Vector

from common import DEFAULT_KEYPOINTS_PATH, DEFAULT_MODEL_PATH, FRONT_AXIS, load_keypoints
from generate import import_remote, make_materials_unlit, reset_scene

FRONT_FACE_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0))


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--keypoints", type=Path, default=DEFAULT_KEYPOINTS_PATH)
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
    background = scene.world.node_tree.nodes.get("Background") if scene.world.node_tree else None
    if background is not None:
        background.inputs["Color"].default_value = (0.18, 0.18, 0.2, 1.0)
        background.inputs["Strength"].default_value = 1.0
    scene.render.film_transparent = False


def make_emission_material(name: str, color: tuple[float, float, float, float]) -> bpy.types.Material:
    material = bpy.data.materials.new(name=name)
    if material.node_tree is None:
        return material
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = color
    emission.inputs["Strength"].default_value = 1.0
    links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material


def parent_to_remote(remote: bpy.types.Object, obj: bpy.types.Object) -> None:
    obj.parent = remote
    obj.matrix_parent_inverse = remote.matrix_world.inverted()


def set_local_location(obj: bpy.types.Object, local: Vector) -> None:
    obj.location = local
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)


def add_origin_axes(remote: bpy.types.Object, length: float) -> bpy.types.Object:
    bpy.ops.object.empty_add(type="ARROWS", align="WORLD", location=remote.location)
    axes = bpy.context.active_object
    axes.name = "origin_axes"
    axes.empty_display_size = length
    parent_to_remote(remote, axes)
    set_local_location(axes, Vector((0.0, 0.0, 0.0)))
    return axes


def add_keypoint_markers(
    remote: bpy.types.Object,
    keypoints: list[dict],
    radius: float,
) -> list[bpy.types.Object]:
    colors = (
        (1.0, 0.2, 0.2, 1.0),
        (1.0, 0.8, 0.1, 1.0),
        (0.2, 0.8, 1.0, 1.0),
        (0.8, 0.2, 1.0, 1.0),
    )
    markers: list[bpy.types.Object] = []
    for index, item in enumerate(keypoints):
        name = item["name"]
        local = Vector(item["position"])
        bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=remote.location)
        marker = bpy.context.active_object
        marker.name = f"kpt_{name}"
        marker.data.materials.append(
            make_emission_material(f"kpt_{name}_mat", colors[index % len(colors)])
        )
        parent_to_remote(remote, marker)
        set_local_location(marker, local)
        markers.append(marker)
    return markers


def add_front_face_outline(remote: bpy.types.Object, keypoints: list[dict]) -> bpy.types.Object:
    positions = [tuple(Vector(item["position"])) for item in keypoints]
    mesh = bpy.data.meshes.new("front_face_outline")
    obj = bpy.data.objects.new("front_face_outline", mesh)
    remote.users_collection[0].objects.link(obj)
    mesh.from_pydata(positions, list(FRONT_FACE_EDGES), [])
    mesh.update()
    material = make_emission_material("front_face_outline_mat", (1.0, 1.0, 0.2, 1.0))
    obj.data.materials.append(material)
    parent_to_remote(remote, obj)
    set_local_location(obj, Vector((0.0, 0.0, 0.0)))
    return obj


def add_generator_camera_marker(length: float) -> bpy.types.Object:
    bpy.ops.object.empty_add(type="SINGLE_ARROW", align="WORLD", location=(0.0, 0.0, 0.0))
    marker = bpy.context.active_object
    marker.name = "generator_camera"
    marker.empty_display_size = length
    marker.rotation_euler = (0.0, 0.0, 0.0)
    return marker


def add_front_axis_arrow(remote: bpy.types.Object, length: float) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cone_add(
        radius1=length * 0.08,
        depth=length * 0.2,
        location=remote.location,
    )
    cone = bpy.context.active_object
    cone.name = "front_axis_tip"
    cone.data.materials.append(make_emission_material("front_axis_mat", (0.1, 0.9, 0.2, 1.0)))
    parent_to_remote(remote, cone)
    set_local_location(cone, Vector((0.0, length * 0.9, 0.0)))

    bpy.ops.mesh.primitive_cylinder_add(
        radius=length * 0.03,
        depth=length * 0.8,
        location=remote.location,
    )
    shaft = bpy.context.active_object
    shaft.name = "front_axis_shaft"
    shaft.rotation_euler = (math.pi * 0.5, 0.0, 0.0)
    shaft.data.materials.append(
        make_emission_material("front_axis_mat_shaft", (0.1, 0.9, 0.2, 1.0))
    )
    parent_to_remote(remote, shaft)
    set_local_location(shaft, Vector((0.0, length * 0.4, 0.0)))
    return cone


def setup_view_camera(remote: bpy.types.Object) -> bpy.types.Object:
    camera_data = bpy.data.cameras.new("ViewCamera")
    camera = bpy.data.objects.new("ViewCamera", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    bpy.context.scene.camera = camera

    center, extent = world_center_and_extent(remote)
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


def print_coordinate_report(remote: bpy.types.Object, keypoints: list[dict]) -> None:
    world_front = remote.matrix_world.to_3x3() @ Vector(FRONT_AXIS)
    print("=== Coordinate report (matches generate.py conventions) ===")
    print(f"remote.location (world): {tuple(remote.location)}")
    print(f"remote.rotation_quaternion (w,x,y,z): {tuple(remote.rotation_quaternion)}")
    print(f"remote local +Y in world space: {tuple(world_front)}")
    print("generator camera forward (world): (0.0, 0.0, -1.0)")
    to_camera = -Vector(remote.location)
    if to_camera.length_squared > 0:
        to_camera.normalize()
        print(
            f"dot(to_camera, world +Y): "
            f"{world_front.normalized().dot(to_camera):.6f}"
        )
    print("keypoints (object-local -> world):")
    for item in keypoints:
        local = Vector(item["position"])
        world = remote.matrix_world @ local
        print(f"  {item['name']}: local={tuple(local)} world={tuple(world)}")
    zs = [item["position"][1] for item in keypoints]
    print(f"all keypoints share y={zs[0]:.6f} (front face at max local Y)")


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    keypoints = load_keypoints(args.keypoints.resolve())

    reset_scene()
    remote = import_remote(args.model.resolve())
    make_materials_unlit()
    _, extent = world_center_and_extent(remote)
    axis_length = args.axis_length if args.axis_length is not None else extent * 0.35
    marker_radius = extent * 0.03

    add_origin_axes(remote, axis_length)
    add_front_axis_arrow(remote, axis_length)
    add_keypoint_markers(remote, keypoints, marker_radius)
    add_front_face_outline(remote, keypoints)
    add_generator_camera_marker(axis_length * 0.8)

    setup_view_camera(remote)
    print_coordinate_report(remote, keypoints)

    if args.save_blend is not None:
        args.save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.save_blend.resolve()))
        print(f"Saved blend file: {args.save_blend.resolve()}")

    if args.output is not None:
        render_png(args.output)
        print(f"Saved render: {args.output.resolve()}")

    if args.output is None and args.save_blend is None:
        print("Open the Blender UI to inspect origin_axes (RGB) and kpt_* spheres.")
        print("Re-run with --save-blend or --output to export a file from background mode.")
    return 0


if __name__ == "__main__":
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    raise SystemExit(main(argv))
