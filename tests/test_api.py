import json

import numpy as np
import pycolmap
import pytest

import keystone_sfm
from keystone_sfm.camera_models import create_camera, deviation, image_grid, undistort
from keystone_sfm.matching import merge_keypoints

from synthetic import make_scene, perturbed


# Models that cannot follow a pinhole camera to the corners of a 94 degree field of view: equidistant
# projection without (or with one) distortion coefficient. Pixels, measured.
CONVERSION_LIMITS = {"SIMPLE_FISHEYE": 35.0, "FISHEYE": 35.0, "SIMPLE_RADIAL_FISHEYE": 3.0}


@pytest.mark.parametrize("model", keystone_sfm.CAMERA_MODELS)
def test_convert_pinhole_to_model(model):
    pinhole = pycolmap.Camera(model="PINHOLE", width=800, height=600, params=[600, 600, 400, 300])
    converted = keystone_sfm.convert_camera(pinhole, model)
    assert converted.model.name == model
    pixels, rays = image_grid(pinhole)
    assert deviation(converted, pixels, rays) < CONVERSION_LIMITS.get(model, 0.5)


def test_convert_radial_to_opencv():
    radial = pycolmap.Camera(model="RADIAL", width=800, height=600, params=[600, 400, 300, -0.05, 0.01])
    converted = keystone_sfm.convert_camera(radial, "OPENCV")
    pixels, rays = image_grid(radial)
    assert deviation(converted, pixels, rays) < 1e-3


def test_undistort_keypoints_roundtrip():
    camera = create_camera("OPENCV_FISHEYE", 800, 600, 500, 500, 400, 300)
    camera.params = np.r_[camera.params[:4], 0.05, -0.01, 0, 0]
    points = np.array([[100.0, 100.0], [400.0, 300.0], [700.0, 550.0]])
    pinhole = keystone_sfm.camera_models.pinhole_of(camera)
    moved = undistort(camera, points)
    back = np.asarray(camera.img_from_cam(np.asarray(pinhole.cam_ray_from_img(moved))))
    assert np.allclose(back, points, atol=1e-6)


def test_undistort_image_keeps_centre():
    camera = pycolmap.Camera(model="RADIAL", width=64, height=48, params=[50, 32, 24, -0.1, 0])
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    image[22:26, 30:34] = 255
    undistorted, pinhole = keystone_sfm.undistort_image(image, camera)
    assert pinhole.model.name == "PINHOLE" and undistorted.shape == image.shape
    assert undistorted[24, 32].max() == 255


def test_pose_conventions():
    matches, poses, _ = make_scene("PINHOLE", num_images=3)
    K = np.diag([600.0, 600, 1])
    a = keystone_sfm.Cameras(matches.image_names, cam_from_world=poses, K=K)
    b = keystone_sfm.Cameras(matches.image_names, world_from_cam=a.world_from_cam, K=K)
    assert np.allclose(a.cam_from_world, b.cam_from_world)
    opengl = a.world_from_cam.copy()
    opengl[:, :, 1:3] *= -1  # Flip the camera y and z axes.
    c = keystone_sfm.Cameras(matches.image_names, world_from_cam=opengl, K=K, axes="opengl")
    assert np.allclose(a.cam_from_world, c.cam_from_world)
    with pytest.raises(ValueError):
        keystone_sfm.Cameras(matches.image_names, cam_from_world=poses, world_from_cam=poses, K=K)


def test_cameras_save_load(tmp_path):
    matches, poses, camera = make_scene("OPENCV", num_images=3)
    cameras = keystone_sfm.Cameras(matches.image_names, cam_from_world=poses, cameras=[camera, None, camera], fixed=True)
    cameras.save(tmp_path / "cameras.h5")
    loaded = keystone_sfm.Cameras.load(tmp_path / "cameras.h5")
    assert loaded.image_names == cameras.image_names and loaded.fixed is True
    assert loaded.cameras[1] is None and np.allclose(loaded.cameras[2].params, camera.params)
    K = keystone_sfm.Cameras(matches.image_names, cam_from_world=poses, K=np.eye(3))
    K.save(tmp_path / "k.h5")
    assert np.allclose(keystone_sfm.Cameras.load(tmp_path / "k.h5").K, np.eye(3))


def test_matches_save_load(tmp_path):
    matches, _, _ = make_scene("PINHOLE", num_images=3)
    matches.save(tmp_path / "matches.h5")
    loaded = keystone_sfm.Matches.load(tmp_path / "matches.h5")
    assert loaded.image_names == matches.image_names and loaded.pairs.keys() == matches.pairs.keys()
    assert all(np.array_equal(loaded.pairs[k], matches.pairs[k]) for k in matches.pairs)


def test_matches_from_named():
    keypoints = {"a.jpg": np.zeros((3, 2)), "b.jpg": np.ones((4, 2))}
    matches = keystone_sfm.Matches.from_named(keypoints, {("b.jpg", "a.jpg"): [[0, 1], [3, 2]]},
                                              {"a.jpg": (10, 20), "b.jpg": (10, 20)})
    assert np.array_equal(matches.pairs[0, 1], [[1, 0], [2, 3]])


def test_merge_keypoints():
    points, indices = merge_keypoints([np.array([[10.2, 10.3], [50.0, 50.0]]), np.array([[10.4, 10.1]])], 1.0)
    assert len(points) == 2 and indices[0][0] == indices[1][0]


def test_pair_matcher():
    class Shifted:
        def match_pair(self, path1, path2):
            points = np.array([[10.0, 10.0], [20.0, 30.0]])
            return points, points + 1

    import PIL.Image
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for index in range(3):
            path = pathlib.Path(folder) / f"{index}.png"
            PIL.Image.new("RGB", (40, 50)).save(path)
            paths.append(path)
        matches = keystone_sfm.match_images(paths, matcher=Shifted())
    assert len(matches.pairs) == 3 and all(len(m) == 2 for m in matches.pairs.values())
    assert tuple(matches.image_sizes[0]) == (50, 40)


def test_options_from_dict_and_errors():
    options = keystone_sfm.RefinementOptions(camera_model="OPENCV")
    assert options.camera_model == "OPENCV"
    with pytest.raises(ValueError, match="num_rounds"):
        keystone_sfm.Config.from_dict({"refinement": {"num_round": 3}})
    with pytest.raises(ValueError):
        keystone_sfm.Config.from_dict({"refinement": {"camera_model": "NOT_A_MODEL"}})
    config = keystone_sfm.Config.from_dict({"refinement": {"min_observation_change": "1e-3", "num_rounds": 3.0}})
    assert config.refinement.min_observation_change == 1e-3 and config.refinement.num_rounds == 3


@pytest.mark.parametrize("suffix", [".yaml", ".toml", ".json"])
def test_config_files(tmp_path, suffix):
    config = keystone_sfm.Config.from_dict({"refinement": {"camera_sharing": [0, 0, 1]}}, preset="video")
    config.save(tmp_path / f"config{suffix}")
    loaded = keystone_sfm.Config.load(tmp_path / f"config{suffix}")
    assert loaded == config
    assert loaded.chunking.layout == "sequence" and loaded.refinement.refine_principal_point is False


def test_cli_print_config(capsys):
    from keystone_sfm.cli import main
    main(["--print-config", "--preset", "video", "--camera-model", "OPENCV", "--set", "refinement.num_rounds=3"])
    printed = capsys.readouterr().out
    assert "camera_model: OPENCV" in printed and "num_rounds: 3" in printed and "layout: sequence" in printed


def test_keystone_models_command(capsys):
    from keystone_sfm.install_models import MODELS, main
    from keystone_sfm.models import FEED_FORWARD_MODELS
    main(["install", "pi3x_calib", "dvlt", "pi3x", "--dry-run"])  # Prints the pip commands, runs nothing.
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and "Pi3.git --no-deps" in lines[0] and "dvlt.git --no-deps" in lines[1]
    assert "accelerate" in lines[2]
    main(["list"])
    assert len(capsys.readouterr().out.splitlines()) == len(MODELS)
    # Every model of keystone_sfm.models can be installed by its name.
    assert {name.removesuffix("_streaming") for name in FEED_FORWARD_MODELS} == set(MODELS)


def test_report_records_options():
    matches, poses, camera = make_scene("PINHOLE", num_images=4)
    cameras = keystone_sfm.Cameras(matches.image_names, cam_from_world=perturbed(poses), cameras=camera)
    result = keystone_sfm.refine(cameras, matches, {"num_rounds": 1})
    assert result.report["options"]["num_rounds"] == 1
    json.dumps(result.report)


def test_feed_forward_intrinsics_to_original_pixels():
    """Model-input intrinsics back to original pixels, with the principal point at the image center."""
    from keystone_sfm.models import original_intrinsics
    transforms = np.array([[[0.5, 0, 7], [0, 0.5, 3], [0, 0, 1]]])  # Halved, then padded.
    predicted = np.array([[[300.0, 0, 210], [0, 310, 150], [0, 0, 1]]])
    K = original_intrinsics(predicted, transforms, [(600, 800)])
    assert np.allclose(K[0], [[600, 0, 400], [0, 620, 300], [0, 0, 1]])


def test_model_names_as_init(tmp_path, monkeypatch):
    """A model name is a predict function, unless a file or folder of that name exists; the model loads on use."""
    from keystone_sfm.pipeline import resolve_model
    monkeypatch.chdir(tmp_path)
    assert callable(resolve_model("pi3x")) and resolve_model("sparse/0") == "sparse/0"
    (tmp_path / "pi3x").mkdir()
    assert resolve_model("pi3x") == "pi3x"
