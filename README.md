# Keystone

**Keystone: Proper Refinement Matters More Than Accurate SfM Initialization**<br>
Sithu Aung, Viktor Kocur, Yaqing Ding, Torsten Sattler, Zuzana Kukelova

[Paper](https://arxiv.org/abs/2611.39121) | [Project page](https://keystone-refine.github.io/)

Keystone refines the cameras of a reconstruction. It takes initial poses and intrinsics from any source
(a feed-forward model such as Pi3X, VGGT-μ or DVLT, a calibration tool, or the COLMAP model of another
method), matches the images, and runs rounds of triangulation and bundle adjustment. Only the cameras of the
initialization are used, not its depth or points.

This package is the method as a library and a command. The code that reproduces the paper's benchmarks is
on the [`main` branch](https://github.com/sithu31296/keystone/tree/main).

## Installation

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # a CUDA build of torch
pip install keystone_sfm
```

The package is imported as `keystone_sfm` and installs the command `keystone`. The default matcher (LoMa)
needs a GPU; the refinement runs on the GPU when there is one and on the CPU otherwise.

## Quick start

Refine the cameras of a COLMAP model (from any method) of a folder of images:

```python
import keystone_sfm

result = keystone_sfm.reconstruct("path/to/images", init="path/to/sparse/0")
result.write("out/sparse")                                    # the refined COLMAP model
```

Start from a feed-forward model instead: give a function that returns the cameras of a list of images.
Large scenes are predicted in chunks automatically.

```python
def predict(image_paths):
    world_from_cam, K = my_model(image_paths)                 # K in pixels of the original images
    return keystone_sfm.Cameras(image_paths, world_from_cam=world_from_cam, K=K)

result = keystone_sfm.reconstruct("path/to/images", init=predict, config={"refinement": {"camera_sharing": "size"}})
```

Ready-made scripts for Pi3X, VGGT-μ, VGGT-Ω and DVLT, and for COLMAP and GLUEMAP, are in `examples/`:

```bash
python examples/pi3x.py path/to/images path/to/output
```

Step by step, with your own cameras and matches:

```python
cameras = keystone_sfm.Cameras(image_names, cam_from_world=poses, K=K)   # or Cameras.from_colmap(...)
matches = keystone_sfm.match_images(image_paths)                          # or keystone_sfm.Matches(...)
result = keystone_sfm.refine(cameras, matches, camera_model="SIMPLE_RADIAL", camera_sharing="size")
print(result.report["mean_reprojection_error"], result.report["num_points"])
```

From the command line:

```bash
keystone --images path/to/images --init path/to/sparse/0 --output out
keystone --images path/to/images --init examples/pi3x.py:predict --output out --preset video
```

## Features

[API.md](API.md) has the details, more examples and all options of each:

- **Initial cameras from anywhere**: COLMAP models, saved cameras, poses and intrinsics from any
  feed-forward model (either pose convention, OpenCV or OpenGL axes), with unknown poses or intrinsics
  allowed. See [Initial cameras](API.md#initial-cameras).
- **Large scenes** from feed-forward models are predicted in overlapping chunks and aligned: unordered
  photos, a video, or several videos. See [Chunking](API.md#chunking).
- **Any matcher**: LoMa by default, the matchers of [vismatch](https://github.com/gmberton/vismatch)
  (`pip install keystone_sfm[vismatch]`), your own matcher, or your own matches, with automatic pair
  selection for large scenes. See [Matches](API.md#matches).
- **All COLMAP camera models** but `EQUIRECTANGULAR`, including fisheye and division models, with cameras
  shared per image, per image size, per camera body (EXIF) or in your own groups, and fixed or refined
  intrinsics. See [Camera models](API.md#camera-models) and [refinement options](API.md#refinement-options).
- **Distorted images** for feed-forward models: undistort with a known calibration, predict, and refine
  the original images. See [Distorted images](API.md#distorted-images).
- **GPU refinement**: the rounds run on the GPU when there is one, about four times faster than on the CPU
  with nearly the same results. See [GPU backend](API.md#gpu-backend).
- **Config files** (YAML, TOML, JSON) and presets for photos and videos. See
  [Options and config files](API.md#options-and-config-files) and the [command line](API.md#command-line).

## Citation

```bibtex
@article{aung2026keystone,
  title   = {Keystone: Proper Refinement Matters More Than Accurate SfM Initialization},
  author  = {Sithu Aung and Viktor Kocur and Yaqing Ding and Torsten Sattler and Zuzana Kukelova},
  journal = {arXiv preprint arXiv:2611.39121},
  year    = {2026}
}
```

## License

The code is released under the [MIT license](LICENSE). The models in `examples/` have their own licenses;
the weights of Pi3X, DVLT and VGGT-Ω are for non-commercial use only.

Keystone builds on [COLMAP](https://github.com/colmap/colmap), [PoseLib](https://github.com/PoseLib/PoseLib),
[LoMa](https://github.com/davnords/LoMa) and [MegaLoc](https://github.com/gmberton/MegaLoc).
