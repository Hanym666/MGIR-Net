"""DINOv2 feature extraction used by the multimodal fusion network."""

from __future__ import annotations

import os

import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoModel


class DINOFeatureExtractor(nn.Module):
    def __init__(self, model_path: str):
        super().__init__()
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"DINO local model path not found: {model_path}. "
                "Place the DINOv2-base files under --pretrained_root."
            )
        self.processor = AutoImageProcessor.from_pretrained(
            model_path,
            local_files_only=True,
        )
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        device = next(self.model.parameters()).device
        processor_images = images.detach().cpu() if torch.is_tensor(images) else images
        inputs = self.processor(images=processor_images, return_tensors="pt")
        inputs = {name: value.to(device) for name, value in inputs.items()}
        return self.model(**inputs).last_hidden_state
