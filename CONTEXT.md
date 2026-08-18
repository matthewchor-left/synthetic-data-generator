# Synthetic Data Generator

Generates composited training images with YOLO pose labels by placing a 3D object over real background photos.

## Language

**Nexplayground**:
The 3D object placed into synthetic images; defined by `model/nexplayground.glb`.
_Avoid_: Remote, object, model

**Landmark**:
A semantic keypoint location authored as an EMPTY object inside the Nexplayground GLB.
_Avoid_: Keypoint marker, empty, annotation point

**Synthetic sample**:
One output image plus its YOLO pose label file.
_Avoid_: Frame, example, datapoint

**Background**:
A real photo sampled from `bg/` and used unchanged as the scene backdrop.
_Avoid_: Scene image, plate
