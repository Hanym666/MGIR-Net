from __future__ import annotations

import csv
import os
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

import cv2


def _extract_dish_id(rel_path: str) -> str:
    for part in rel_path.replace("\\", "/").split("/"):
        if part.startswith("dish_"):
            return part
    return ""


def _load_dish_ingredients_text(dish_ingredients_csv: str, max_ingredients: int = 34) -> Dict[str, str]:
    dish_to_names: Dict[str, List[str]] = {}
    with open(dish_ingredients_csv, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            dish_id = (row.get("dish_id") or "").strip()
            ingr_name = (row.get("ingr_name") or "").strip()
            if not dish_id or not ingr_name:
                continue
            names = dish_to_names.setdefault(dish_id, [])
            if ingr_name not in names:
                names.append(ingr_name)

    return {dish_id: ", ".join(names[:max_ingredients]) for dish_id, names in dish_to_names.items()}


dino_transform = T.Compose(
    [
        T.Resize((224, 224)),
        T.ToTensor(),
    ]
)


class NutritionRGBDText(Dataset):
    """Load paired images, raw depth, nutrition targets, and ingredient text."""

    def __init__(
        self,
        imagery_root: str,
        rgb_txt_file: str,
        rgbd_txt_file: str,
        *,
        dish_ingredients_csv: str,
        max_ingredients: int = 34,
        transform: Optional[T.Compose] = None,
        depth_subdir: str = "realsense_overhead",
        depth_raw_name: str = "depth_raw.png",
        depth_clip_min: float = 100.0,
        depth_clip_max: float = 4000.0,
        depth_out_h: int = 384,
        depth_out_w: int = 384,
    ) -> None:
        self.imagery_root = imagery_root
        self.transform = transform
        self.dish_to_text = _load_dish_ingredients_text(dish_ingredients_csv, max_ingredients=max_ingredients)
        self.depth_subdir = depth_subdir
        self.depth_raw_name = depth_raw_name
        self.depth_clip_min = depth_clip_min
        self.depth_clip_max = depth_clip_max
        self.depth_out_h = depth_out_h
        self.depth_out_w = depth_out_w

        with open(rgb_txt_file, "r", encoding="utf-8") as f:
            lines_rgb = f.readlines()
        with open(rgbd_txt_file, "r", encoding="utf-8") as f:
            lines_rgbd = f.readlines()

        if len(lines_rgb) != len(lines_rgbd):
            # Keep going but warn: alignment depends on file order.
            print(f"[WARN] rgb lines={len(lines_rgb)} != rgbd lines={len(lines_rgbd)}")

        self.rgb_paths: List[str] = []
        self.rgbd_paths: List[str] = []
        self.labels: List[str] = []
        self.calories: List[np.ndarray] = []
        self.mass: List[np.ndarray] = []
        self.fat: List[np.ndarray] = []
        self.carb: List[np.ndarray] = []
        self.protein: List[np.ndarray] = []
        self.dish_ids: List[str] = []

        for line in lines_rgb:
            parts = line.strip().split()
            rel_rgb = parts[0]
            label = parts[1]
            cal, mass, fat, carb, protein = parts[2:7]

            self.rgb_paths.append(os.path.join(imagery_root, rel_rgb))
            self.labels.append(str(label))
            self.calories.append(np.array(float(cal)))
            self.mass.append(np.array(float(mass)))
            self.fat.append(np.array(float(fat)))
            self.carb.append(np.array(float(carb)))
            self.protein.append(np.array(float(protein)))
            self.dish_ids.append(_extract_dish_id(rel_rgb))

        for line in lines_rgbd:
            rel_rgbd = line.strip().split()[0]
            self.rgbd_paths.append(os.path.join(imagery_root, rel_rgbd))

    def __len__(self) -> int:
        return len(self.rgb_paths)

    def _load_depth_raw(self, dish_id: str) -> torch.Tensor:
        """Load depth_raw for a single dish (run in DataLoader worker, parallelised)."""
        base = os.path.join(self.imagery_root, self.depth_subdir)
        path = os.path.join(base, str(dish_id), self.depth_raw_name)
        z = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        h, w = self.depth_out_h, self.depth_out_w
        if z is None:
            z = np.zeros((h, w), dtype=np.float32)
        else:
            if z.ndim == 3:
                z = z[:, :, 0]
            z = z.astype(np.float32)
            if z.shape[0] != h or z.shape[1] != w:
                z = cv2.resize(z, (w, h), interpolation=cv2.INTER_NEAREST)
        z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        if self.depth_clip_max > 0:
            z[z > self.depth_clip_max] = self.depth_clip_max
        if self.depth_clip_min > 0:
            pos = z > 0
            z[pos & (z < self.depth_clip_min)] = self.depth_clip_min
        return torch.from_numpy(z).unsqueeze(0)  # [1,H,W]

    def __getitem__(self, index: int):
        rgb = cv2.imread(self.rgb_paths[index])
        rgbd = cv2.imread(self.rgbd_paths[index])
        if rgb is None or rgbd is None:
            raise FileNotFoundError(f"Failed to read: {self.rgb_paths[index]} or {self.rgbd_paths[index]}")

        rgb = Image.fromarray(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
        rgbd = Image.fromarray(cv2.cvtColor(rgbd, cv2.COLOR_BGR2RGB))

        rgb_dino = dino_transform(rgb)

        if self.transform is not None:
            rgb = self.transform(rgb)
            rgbd = self.transform(rgbd)

        # Preserve the sample layout expected by the training loop.
        points_tensor = torch.zeros((1, 6), dtype=torch.float32)

        dish_id = self.dish_ids[index]
        text = self.dish_to_text.get(dish_id, "")
        depth_raw = self._load_depth_raw(dish_id)

        return (
            rgb,
            self.labels[index],
            self.calories[index],
            self.mass[index],
            self.fat[index],
            self.carb[index],
            self.protein[index],
            rgbd,
            points_tensor,
            rgb_dino,
            text,
            depth_raw,
        )
