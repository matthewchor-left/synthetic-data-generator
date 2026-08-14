#!/usr/bin/env python3
"""Blender background synthetic dataset generator for the remote GLB."""

from __future__ import annotations

import argparse
import math
import random
import sys
import tempfile
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import bpy
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

from common import (
    DEFAULT_CONE_HALF_ANGLE_DEG,
    cos_cone_half_angle_deg,
    DEFAULT_BG_DIR,
    DEFAULT_KEYPOINTS_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_DIR,
    alpha_mask_bbox,
    bbox_to_yolo,
    composite_rgba_over_rgb,
    format_yolo_pose_label,
    list_backgrounds,
    load_keypoints,
    sample_light_ray_direction,
    sample_orientation,
    rotation_from_neg_z_to_direction,
    validate_generation_args,
    write_data_yaml,
)

CAMERA_FORWARD = (0.0, 0.0, -1.0)
SUN_NAME = "KeyLight"
OBJECT_DISTANCE = 1.0
MAX_PLACEMENT_ATTEMPTS = 256
MIN_RENDER_PIXELS = 4.0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--scale-min", type=float, default=0.10)
    parser.add_argument("--scale-max", type=float, default=0.40)
    parser.add_argument(
        "--cone-half-angle-deg",
        type=float,
        default=DEFAULT_CONE_HALF_ANGLE_DEG,
        help="Max tilt of object +Y from camera-facing direction (degrees)",
    )
    parser.add_argument("--bg-dir", type=Path, default=DEFAULT_BG_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--keypoints", type=Path, default=DEFAULT_KEYPOINTS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--light-energy-min", type=float, default=0.5)
    parser.add_argument("--light-energy-max", type=float, default=3.0)
    parser.add_argument("--exposure-min", type=float, default=-1.0)
    parser.add_argument("--exposure-max", type=float, default=1.0)
    parser.add_argument("--light-temperature-min", type=float, default=3000.0)
    parser.add_argument("--light-temperature-max", type=float, default=7500.0)
    return parser.parse_args(argv)


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_remote(model_path: Path) -> bpy.types.Object:
    bpy.ops.import_scene.gltf(filepath=str(model_path.resolve()))
    meshes = [obj for obj in bpy.context.selected_objects if obj.type == "MESH"]
    if not meshes:
        raise SystemExit(f"No mesh objects imported from: {model_path}")
    bpy.context.view_layer.objects.active = meshes[0]
    for obj in meshes:
        obj.select_set(True)
    if len(meshes) > 1:
        bpy.ops.object.join()
    remote = bpy.context.view_layer.objects.active
    remote.name = "remote"
    remote.select_set(False)
    bpy.context.view_layer.update()
    return remote


def local_mesh_extent(remote: bpy.types.Object) -> float:
    extents = [
        max(corner[i] for corner in remote.bound_box) - min(corner[i] for corner in remote.bound_box)
        for i in range(3)
    ]
    return max(extents)


def make_materials_unlit() -> None:
    for material in bpy.data.materials:
        if not material.use_nodes or material.node_tree is None:
            continue
        nodes = material.node_tree.nodes
        links = material.node_tree.links
        principled = nodes.get("Principled BSDF")
        output = nodes.get("Material Output")
        if principled is None or output is None:
            continue
        emission = nodes.new("ShaderNodeEmission")
        emission.inputs["Strength"].default_value = 1.0
        base_input = principled.inputs["Base Color"]
        if base_input.is_linked:
            links.new(base_input.links[0].from_socket, emission.inputs["Color"])
        else:
            emission.inputs["Color"].default_value = base_input.default_value
        links.new(emission.outputs["Emission"], output.inputs["Surface"])
        nodes.remove(principled)


def setup_sun_light() -> bpy.types.Object:
    sun = bpy.data.objects.get(SUN_NAME)
    if sun is None:
        light_data = bpy.data.lights.new(SUN_NAME, type="SUN")
        light_data.use_shadow = False
        light_data.color = (1.0, 1.0, 1.0)
        light_data.use_temperature = True
        sun = bpy.data.objects.new(SUN_NAME, light_data)
        bpy.context.scene.collection.objects.link(sun)
        sun.location = (0.0, 0.0, 0.0)
    sun.hide_render = False
    return sun


def apply_sample_lighting(
    rng: random.Random,
    scene: bpy.types.Scene,
    sun: bpy.types.Object,
    *,
    light_energy_min: float,
    light_energy_max: float,
    exposure_min: float,
    exposure_max: float,
    light_temperature_min: float,
    light_temperature_max: float,
    cone_half_angle_deg: float,
) -> None:
    ray_dir = sample_light_ray_direction(rng, CAMERA_FORWARD, cone_half_angle_deg)
    qx, qy, qz, qw = rotation_from_neg_z_to_direction(ray_dir)
    sun.rotation_mode = "QUATERNION"
    sun.rotation_quaternion = (qw, qx, qy, qz)
    sun.data.energy = rng.uniform(light_energy_min, light_energy_max)
    sun.data.temperature = rng.uniform(light_temperature_min, light_temperature_max)
    scene.view_settings.exposure = rng.uniform(exposure_min, exposure_max)


def setup_camera() -> bpy.types.Object:
    camera_data = bpy.data.cameras.new("Camera")
    camera_data.type = "PERSP"
    camera_data.lens = 50.0
    camera = bpy.data.objects.new("Camera", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    camera.location = (0.0, 0.0, 0.0)
    camera.rotation_euler = (0.0, 0.0, 0.0)
    bpy.context.scene.camera = camera
    return camera


def setup_render(scene: bpy.types.Scene, width: int, height: int) -> None:
    for engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "CYCLES"):
        try:
            scene.render.engine = engine
            break
        except TypeError:
            continue
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    if hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = 1
    if hasattr(scene, "eevee_next"):
        scene.eevee_next.taa_render_samples = 1
    if scene.render.engine == "CYCLES":
        scene.cycles.samples = 1
    if scene.world is not None:
        scene.world.color = (0.0, 0.0, 0.0)
    for obj in bpy.data.objects:
        if obj.type == "LIGHT" and obj.name != SUN_NAME:
            obj.hide_render = True


def load_background_image(path: Path) -> bpy.types.Image:
    image = bpy.data.images.load(str(path.resolve()))
    if image.size[0] <= 0 or image.size[1] <= 0:
        raise SystemExit(f"Invalid background image dimensions: {path}")
    return image


def image_to_rgb_pixels(image: bpy.types.Image) -> list[float]:
    width, height = image.size
    pixels = list(image.pixels)
    if len(pixels) == width * height * 4:
        rgb: list[float] = []
        for index in range(width * height):
            offset = index * 4
            rgb.extend(pixels[offset : offset + 3])
        return rgb
    if len(pixels) == width * height * 3:
        return pixels
    raise SystemExit(f"Unexpected pixel buffer length for {image.filepath}")


def render_foreground(scene: bpy.types.Scene) -> list[float]:
    width, height = scene.render.resolution_x, scene.render.resolution_y
    expected = width * height * 4
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "fg.png")
        prev_filepath = scene.render.filepath
        scene.render.filepath = path
        try:
            bpy.ops.render.render(write_still=True)
        finally:
            scene.render.filepath = prev_filepath
        image = bpy.data.images.load(path)
        try:
            pixels = list(image.pixels)
        finally:
            bpy.data.images.remove(image)
    if len(pixels) < expected:
        raise RuntimeError("Render result pixel buffer shorter than expected")
    return pixels[:expected]


def set_remote_transform(
    remote: bpy.types.Object,
    location: tuple[float, float, float],
    rotation_quat: tuple[float, float, float, float],
    scale: float,
) -> None:
    remote.location = location
    remote.rotation_mode = "QUATERNION"
    qx, qy, qz, qw = rotation_quat
    remote.rotation_quaternion = (qw, qx, qy, qz)
    remote.scale = (scale, scale, scale)
    bpy.context.view_layer.update()


def project_keypoints(
    scene: bpy.types.Scene,
    camera: bpy.types.Object,
    remote: bpy.types.Object,
    keypoints_local: list[tuple[float, float, float]],
) -> list[tuple[float, float]]:
    matrix = remote.matrix_world
    projected: list[tuple[float, float]] = []
    for point in keypoints_local:
        world = matrix @ Vector(point)
        co = world_to_camera_view(scene, camera, world)
        projected.append((co.x, 1.0 - co.y))
    return projected


def projected_bounds(
    scene: bpy.types.Scene,
    camera: bpy.types.Object,
    remote: bpy.types.Object,
) -> tuple[float, float, float, float] | None:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_remote = remote.evaluated_get(depsgraph)
    mesh = eval_remote.to_mesh()
    try:
        matrix = eval_remote.matrix_world
        min_x = math.inf
        min_y = math.inf
        max_x = -math.inf
        max_y = -math.inf
        for vertex in mesh.vertices:
            co = world_to_camera_view(scene, camera, matrix @ vertex.co)
            if co.z <= 0.0:
                continue
            x = co.x
            y = 1.0 - co.y
            min_x = min(min_x, x)
            min_y = min(min_y, y)
            max_x = max(max_x, x)
            max_y = max(max_y, y)
        if max_x < min_x or max_y < min_y:
            return None
        return (min_x, min_y, max_x, max_y)
    finally:
        eval_remote.to_mesh_clear()


def bounds_size(bounds: tuple[float, float, float, float]) -> tuple[float, float]:
    x0, y0, x1, y1 = bounds
    return (max(0.0, x1 - x0), max(0.0, y1 - y0))


def bounds_fully_inside(bounds: tuple[float, float, float, float]) -> bool:
    x0, y0, x1, y1 = bounds
    return x0 >= 0.0 and y0 >= 0.0 and x1 <= 1.0 and y1 <= 1.0


def keypoints_fully_inside(keypoints: list[tuple[float, float]]) -> bool:
    return all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in keypoints)


def projected_longest_pixels(
    scene: bpy.types.Scene,
    camera: bpy.types.Object,
    remote: bpy.types.Object,
    image_width: int,
    image_height: int,
) -> float | None:
    bounds = projected_bounds(scene, camera, remote)
    if bounds is None:
        return None
    width_norm, height_norm = bounds_size(bounds)
    longest = max(width_norm * image_width, height_norm * image_height)
    if longest <= 1e-6:
        return None
    return longest


def estimate_scale(
    scene: bpy.types.Scene,
    camera: bpy.types.Object,
    remote: bpy.types.Object,
    rotation: tuple[float, float, float, float],
    target_fraction: float,
    image_width: int,
    image_height: int,
) -> float | None:
    target_pixels = target_fraction * min(image_width, image_height)
    lo = 1.0 / max(local_mesh_extent(remote), 1e-6) / 1000.0
    hi = 100.0
    for _ in range(64):
        mid = (lo + hi) * 0.5
        set_remote_transform(
            remote,
            (0.0, 0.0, -OBJECT_DISTANCE),
            rotation,
            mid,
        )
        longest = projected_longest_pixels(scene, camera, remote, image_width, image_height)
        if longest is None:
            lo = mid
            continue
        if longest < target_pixels:
            lo = mid
        else:
            hi = mid
    set_remote_transform(
        remote,
        (0.0, 0.0, -OBJECT_DISTANCE),
        rotation,
        hi,
    )
    longest = projected_longest_pixels(scene, camera, remote, image_width, image_height)
    if longest is None:
        return None
    return hi


def center_remote(
    scene: bpy.types.Scene,
    camera: bpy.types.Object,
    remote: bpy.types.Object,
    target_cx: float,
    target_cy: float,
) -> bool:
    bpy.context.view_layer.update()
    depth = abs(remote.location.z - camera.location.z)
    for _ in range(12):
        bounds = projected_bounds(scene, camera, remote)
        if bounds is None:
            return False
        current_cx = (bounds[0] + bounds[2]) * 0.5
        current_cy = (bounds[1] + bounds[3]) * 0.5
        if abs(current_cx - target_cx) < 1e-4 and abs(current_cy - target_cy) < 1e-4:
            return True
        frame = camera.data.view_frame(scene=scene)
        frame_width = abs(frame[2].x - frame[0].x)
        frame_height = abs(frame[2].y - frame[0].y)
        delta = Vector(
            (
                (target_cx - current_cx) * frame_width * depth,
                (current_cy - target_cy) * frame_height * depth,
                0.0,
            )
        )
        remote.location += camera.matrix_world.to_3x3() @ delta
        bpy.context.view_layer.update()
    bounds = projected_bounds(scene, camera, remote)
    if bounds is None:
        return False
    current_cx = (bounds[0] + bounds[2]) * 0.5
    current_cy = (bounds[1] + bounds[3]) * 0.5
    return abs(current_cx - target_cx) < 1e-3 and abs(current_cy - target_cy) < 1e-3


def facing_constraint_ok(remote: bpy.types.Object, cos_cone: float) -> bool:
    world_y = remote.matrix_world.to_3x3() @ Vector((0.0, 1.0, 0.0))
    if world_y.length_squared <= 1e-24:
        return False
    world_y.normalize()
    return world_y.dot(Vector(CAMERA_FORWARD)) <= -cos_cone + 1e-6


def projected_pixel_size(
    bounds: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> tuple[float, float]:
    width_norm, height_norm = bounds_size(bounds)
    return width_norm * image_width, height_norm * image_height


def bounds_large_enough_to_render(
    bounds: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> bool:
    bbox_w, bbox_h = projected_pixel_size(bounds, image_width, image_height)
    return min(bbox_w, bbox_h) >= MIN_RENDER_PIXELS


def choose_placement(
    rng: random.Random,
    scene: bpy.types.Scene,
    camera: bpy.types.Object,
    remote: bpy.types.Object,
    keypoints_local: list[tuple[float, float, float]],
    image_width: int,
    image_height: int,
    scale_min: float,
    scale_max: float,
    cone_half_angle_deg: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float], float] | None:
    cos_cone = cos_cone_half_angle_deg(cone_half_angle_deg)
    target_fraction = rng.uniform(scale_min, scale_max)
    for _ in range(MAX_PLACEMENT_ATTEMPTS):
        rotation = sample_orientation(rng, CAMERA_FORWARD, cone_half_angle_deg)
        scale = estimate_scale(
            scene,
            camera,
            remote,
            rotation,
            target_fraction,
            image_width,
            image_height,
        )
        if scale is None or scale <= 0.0:
            continue
        set_remote_transform(
            remote,
            (0.0, 0.0, -OBJECT_DISTANCE),
            rotation,
            scale,
        )
        if not facing_constraint_ok(remote, cos_cone):
            continue
        bounds = projected_bounds(scene, camera, remote)
        if bounds is None:
            continue
        width_norm, height_norm = bounds_size(bounds)
        if not bounds_large_enough_to_render(bounds, image_width, image_height):
            continue
        margin_x = width_norm * 0.5
        margin_y = height_norm * 0.5
        if margin_x >= 1.0 or margin_y >= 1.0:
            continue
        center_x = rng.uniform(margin_x, 1.0 - margin_x)
        center_y = rng.uniform(margin_y, 1.0 - margin_y)
        if not center_remote(scene, camera, remote, center_x, center_y):
            continue
        if not facing_constraint_ok(remote, cos_cone):
            continue
        bounds = projected_bounds(scene, camera, remote)
        keypoints = project_keypoints(scene, camera, remote, keypoints_local)
        if bounds is None or not bounds_large_enough_to_render(bounds, image_width, image_height):
            continue
        if not bounds_fully_inside(bounds) or not keypoints_fully_inside(keypoints):
            continue
        location = tuple(remote.location)
        return location, rotation, scale
    return None


def save_jpeg(path: Path, width: int, height: int, rgb_pixels: list[float]) -> None:
    image = bpy.data.images.new("composite", width=width, height=height, alpha=False)
    scene = bpy.context.scene
    settings = scene.render.image_settings
    prev_format = settings.file_format
    prev_quality = settings.quality
    rgba_pixels: list[float] = []
    for index in range(width * height):
        offset = index * 3
        rgba_pixels.extend(rgb_pixels[offset : offset + 3])
        rgba_pixels.append(1.0)
    try:
        image.pixels.foreach_set(rgba_pixels)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.filepath_raw = str(path.resolve())
        image.file_format = "JPEG"
        settings.file_format = "JPEG"
        settings.quality = 95
        image.save()
    finally:
        settings.file_format = prev_format
        settings.quality = prev_quality
        bpy.data.images.remove(image)


def ensure_output_dirs(output_dir: Path) -> None:
    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    validate_generation_args(
        count=args.count,
        val_fraction=args.val_fraction,
        scale_min=args.scale_min,
        scale_max=args.scale_max,
        cone_half_angle_deg=args.cone_half_angle_deg,
        light_energy_min=args.light_energy_min,
        light_energy_max=args.light_energy_max,
        exposure_min=args.exposure_min,
        exposure_max=args.exposure_max,
        light_temperature_min=args.light_temperature_min,
        light_temperature_max=args.light_temperature_max,
        model_path=args.model.resolve(),
        output_dir=args.output.resolve(),
        overwrite=args.overwrite,
    )
    backgrounds = list_backgrounds(args.bg_dir.resolve())
    keypoints = load_keypoints(args.keypoints.resolve())
    keypoints_local = [tuple(item["position"]) for item in keypoints]
    rng = random.Random(args.seed)
    cos_cone = cos_cone_half_angle_deg(args.cone_half_angle_deg)

    reset_scene()
    remote = import_remote(args.model.resolve())
    camera = setup_camera()
    sun = setup_sun_light()
    scene = bpy.context.scene

    ensure_output_dirs(args.output.resolve())
    if args.overwrite:
        for split in ("train", "val"):
            for directory in (
                args.output / "images" / split,
                args.output / "labels" / split,
            ):
                for path in directory.glob("*"):
                    if path.is_file():
                        path.unlink()

    generated = 0
    index = 0
    while generated < args.count:
        index += 1
        bg_path = backgrounds[rng.randrange(len(backgrounds))]
        bg_image = load_background_image(bg_path)
        width, height = bg_image.size
        setup_render(scene, width, height)
        bg_pixels = image_to_rgb_pixels(bg_image)

        placement = choose_placement(
            rng,
            scene,
            camera,
            remote,
            keypoints_local,
            width,
            height,
            args.scale_min,
            args.scale_max,
            args.cone_half_angle_deg,
        )
        bpy.data.images.remove(bg_image)
        if placement is None:
            raise SystemExit(
                f"Failed to place remote fully inside frame after "
                f"{MAX_PLACEMENT_ATTEMPTS} attempts for sample {index}"
            )

        location, rotation, scale = placement
        set_remote_transform(remote, location, rotation, scale)
        if not facing_constraint_ok(remote, cos_cone):
            raise SystemExit(f"Facing constraint violated for sample {index}")
        apply_sample_lighting(
            rng,
            scene,
            sun,
            light_energy_min=args.light_energy_min,
            light_energy_max=args.light_energy_max,
            exposure_min=args.exposure_min,
            exposure_max=args.exposure_max,
            light_temperature_min=args.light_temperature_min,
            light_temperature_max=args.light_temperature_max,
            cone_half_angle_deg=args.cone_half_angle_deg,
        )
        foreground = render_foreground(scene)
        mask_bbox = alpha_mask_bbox(foreground, width, height)
        if mask_bbox is None:
            raise SystemExit(f"Rendered sample {index} has empty alpha mask")
        x0, y0, x1, y1 = mask_bbox
        if x0 < 0.0 or y0 < 0.0 or x1 > width or y1 > height:
            raise SystemExit(f"Rendered alpha bbox clipped for sample {index}")

        keypoints_projected = project_keypoints(scene, camera, remote, keypoints_local)
        if not keypoints_fully_inside(keypoints_projected):
            raise SystemExit(f"Rendered keypoints clipped for sample {index}")

        composite = composite_rgba_over_rgb(bg_pixels, foreground, width, height)
        split = "val" if rng.random() < args.val_fraction else "train"
        stem = f"{generated:06d}"
        image_path = args.output / "images" / split / f"{stem}.jpg"
        label_path = args.output / "labels" / split / f"{stem}.txt"
        save_jpeg(image_path, width, height, composite)

        bbox_norm = bbox_to_yolo(mask_bbox, width, height)
        label = format_yolo_pose_label(
            0,
            bbox_norm,
            [(x, y, 2) for x, y in keypoints_projected],
        )
        label_path.write_text(label + "\n", encoding="utf-8")
        generated += 1

    write_data_yaml(args.output.resolve(), len(keypoints))
    print(f"Generated {generated} samples in {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    raise SystemExit(main(argv))
