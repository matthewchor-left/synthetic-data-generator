# Synthetic remote pose dataset generator

Blender-based generator that composites one `model/remote.glb` instance over random
backgrounds from `bg/` and writes YOLO pose labels.

## Invocation

```bash
blender --background --python generate.py -- --count 1000
```

On macOS when `blender` is not on `PATH`, use the app bundle binary:

```bash
/Applications/Blender.app/Contents/MacOS/Blender --background --python generate.py -- --count 1000
```

Common options:

```bash
blender --background --python generate.py -- \
  --count 1000 \
  --seed 42 \
  --val-fraction 0.2 \
  --scale-min 0.10 \
  --scale-max 0.40 \
  --cone-half-angle-deg 80 \
  --bg-dir bg \
  --model model/remote.glb \
  --keypoints model/keypoints_model.json \
  --output output \
  --overwrite
```

Initialize or refresh keypoints without Blender:

```bash
python3 extract_keypoints.py
```

Run stdlib checks (no Blender required):

```bash
python3 check.py
```

Visualize object-local axes and keypoints in Blender (same import path as generation):

```bash
blender --python visualize_model.py
blender --background --python visualize_model.py -- \
  --output model/viz.png \
  --save-blend model/viz.blend
```

The script parents RGB axis arrows and a green +Y arrow to the imported `remote`
object origin, marks each configured keypoint, and prints local/world coordinates.

## Output layout

```text
output/
  images/{train,val}/*.jpg
  labels/{train,val}/*.txt
  data.yaml
```

`data.yaml` is Ultralytics/YOLO pose compatible:

```yaml
path: /absolute/path/to/output
train: images/train
val: images/val
names:
  0: remote
kpt_shape: [4, 3]
```

Each label line is:

```text
0 x_center y_center width height x1 y1 2 x2 y2 2 x3 y3 2 x4 y4 2
```

BBox values are normalized to image width/height and come from the rendered alpha
mask. Keypoints use the same normalization. Visibility is always `2`.

## Coordinate conventions

- Blender camera is fixed at the origin with zero rotation. A Blender camera looks
  along its local **-Z** axis, so world camera forward is `(0, 0, -1)`.
- The remote is placed in front of the camera at negative world Z.
- Object local **+Y** is the front normal (Blender green axis). Each sample rotates
  the remote so its world +Y lies uniformly in a solid-angle cone toward the camera
  (default half-angle 80°, configurable via `--cone-half-angle-deg`), enforcing
  `dot(camera_forward, object_world_+Y) <= -cos(angle)`, then applies uniform
  roll about local +Y.
- Keypoints are defined in imported object-local space. They are the four corners
  of the mesh axis-aligned bounding-box face at maximum local Y, ordered:
  `top_left`, `top_right`, `bottom_right`, `bottom_left`, using +Z as up on
  that face.
- `extract_keypoints.py` computes these corners from the GLB root object's local
  space (first scene root node), matching Blender's imported object coordinates.

## Rendering

- Background images are sampled uniformly with replacement from `bg/**/*.jpg|jpeg|png`.
- Background resolution and aspect ratio are preserved; composited output is JPEG
  quality 95.
- Materials are converted to emission so colors/textures render flat/unlit with no
  scene lights, metallic response, or shadows.
- The remote is rendered with a transparent film (PNG/RGBA) and alpha-composited over the
  background. Blender 5.2 background mode writes the foreground to a temporary PNG because the
  `Render Result` pixel buffer stays empty. Final composited images are saved as JPEG quality 95.

## Safety checks

Generation fails clearly when:

- no backgrounds are found
- the model or keypoint config is missing/invalid
- `--count`, `--val-fraction`, or scale bounds are invalid
- output already contains generated data and `--overwrite` is not set
- placement cannot keep the full object and all keypoints inside the frame
