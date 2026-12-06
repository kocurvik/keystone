"""Shared steps of the dataset scripts. Every scene becomes <output>/<scene>/images and <output>/<scene>/colmap_gt."""

from pathlib import Path

from PIL import Image
import pycolmap


def resize_long_edge(image, long_edge):
    """Resize a PIL image so that its long edge has long_edge pixels."""
    resample = Image.LANCZOS if max(image.size) > long_edge else Image.BICUBIC
    return image.resize(tuple(int(round(side * long_edge / max(image.size))) for side in image.size), resample)


def crop_to_multiple(image, multiple=16):
    """Crop the center of a PIL image so that both sides are multiples of `multiple` pixels."""
    width, height = image.size
    left = width // 2 - width // multiple * multiple // 2
    top = height // 2 - height // multiple * multiple // 2
    return image.crop((left, top, left + width // multiple * multiple, top + height // multiple * multiple))


def adapt_camera(camera, size, long_edge=None):
    """Adapt a camera in place to its image after resize_long_edge (if long_edge is given) and a center crop
    to size = (width, height)."""
    resized = size
    if long_edge is not None:
        scale = long_edge / max(camera.width, camera.height)
        resized = int(round(camera.width * scale)), int(round(camera.height * scale))
    camera.rescale(*resized)
    camera.principal_point_x -= resized[0] // 2 - size[0] // 2
    camera.principal_point_y -= resized[1] // 2 - size[1] // 2
    camera.width, camera.height = size


def write_ground_truth(scene_dir, cameras, images):
    """Write <scene_dir>/colmap_gt: cameras and poses, no 3D points.

    cameras: {camera_id: pycolmap.Camera}; images: (image_id, name, camera_id, cam_from_world) tuples.
    """
    model = pycolmap.Reconstruction()
    for image_id, name, camera_id, cam_from_world in images:
        if camera_id not in model.cameras:
            camera = pycolmap.Camera(cameras[camera_id].todict())
            camera.camera_id = camera_id
            model.add_camera_with_trivial_rig(camera)
        model.add_image_with_trivial_frame(pycolmap.Image(name=name, image_id=image_id, camera_id=camera_id),
                                           cam_from_world)
    directory = Path(scene_dir) / "colmap_gt"
    directory.mkdir(parents=True, exist_ok=True)
    model.write_text(str(directory))
