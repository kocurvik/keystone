"""MegaLoc global image descriptors for retrieval (https://github.com/gmberton/MegaLoc)."""

import numpy as np
from PIL import Image
import torch
from torchvision import transforms


class MegaLoc:
    def __init__(self):
        self.model = torch.hub.load("gmberton/MegaLoc", "get_trained_model").cuda().eval()
        self.transform = transforms.Compose([
            transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    @torch.inference_mode()
    def describe(self, image_paths):
        """Unit-length descriptors (N, D); their dot product is the similarity of two images."""
        descriptors = []
        for path in image_paths:
            with Image.open(path) as image:
                descriptor = self.model(self.transform(image.convert("RGB"))[None].cuda())[0]
            descriptors.append(torch.nn.functional.normalize(descriptor, dim=0).float().cpu().numpy())
        return np.stack(descriptors)
