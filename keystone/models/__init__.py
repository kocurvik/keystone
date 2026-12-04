"""Feed-forward reconstruction models and the feature matcher.

A model's predict(image_paths, ...) returns camera-to-world poses (N, 4, 4), intrinsics (N, 3, 3) in the
pixels of the model input, and the transforms (N, 3, 3) from original to model-input pixels.
"""


def create_model(name):
    if name == "pi3x":
        from keystone.models.pi3x import Pi3X
        return Pi3X()
    if name == "pi3x_calib":
        from keystone.models.pi3x import Pi3X
        return Pi3X(calibrated=True)
    if name == "dvlt":
        from keystone.models.dvlt import DVLT
        return DVLT()
    if name == "vggt_omega":
        from keystone.models.vggt_omega import VGGTOmega
        return VGGTOmega()
    if name == "vggt_mu":
        from keystone.models.vggt_mu import VGGTMu
        return VGGTMu()
    raise ValueError(f"Unknown model {name!r}; choose from pi3x, pi3x_calib, dvlt, vggt_omega, vggt_mu")
