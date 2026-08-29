"""
VEDAI Detection Dataset (YOLO format labels, single & dual stream)
"""

import os
from typing import Callable, Optional

import torch
from PIL import Image
import torchvision.transforms.functional as TVF

from ...core import register
from .._misc import convert_to_tv_tensor
from ._dataset import DetDataset


VEDAI_CLASS_NAMES = ['car', 'truck', 'pickup', 'tractor', 'camping_car', 'van', 'boat', 'others']


@register()
class VEDAIDualDetection(DetDataset):
    """VEDAI Dual-Stream Detection Dataset (RGB + IR aligned).

    Assumes paired RGB/IR images share the same base filename and the same
    YOLO-format labels. Uses RGB labels as the shared annotation source.
    """
    __inject__ = ["transforms"]

    def __init__(
        self,
        img_folder: str,
        ir_folder: str,
        ann_folder: str,
        class_names: list = None,
        transforms: Optional[Callable] = None,
    ):
        self.img_folder = img_folder
        self.ir_folder = ir_folder
        self.ann_folder = ann_folder
        self.transforms = transforms

        if class_names is None:
            class_names = VEDAI_CLASS_NAMES
        self.class_names = class_names
        self.num_classes = len(class_names)

        image_exts = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']
        self.image_list = []
        self.ir_list = []
        self.label_list = []

        for fname in sorted(os.listdir(img_folder)):
            name, ext = os.path.splitext(fname)
            if ext.lower() in image_exts:
                img_path = os.path.join(img_folder, fname)
                ann_path = os.path.join(ann_folder, name + '.txt')

                # Find matching IR image
                ir_path = os.path.join(ir_folder, fname)
                if not os.path.exists(ir_path):
                    # Try with different extensions
                    for ext_try in ['.png', '.jpg', '.jpeg', '.bmp']:
                        ir_path_try = os.path.join(ir_folder, name + ext_try)
                        if os.path.exists(ir_path_try):
                            ir_path = ir_path_try
                            break

                self.image_list.append(img_path)
                self.ir_list.append(ir_path)
                self.label_list.append(ann_path)

        print(f"VEDAI Dual dataset loaded: {len(self.image_list)} samples (RGB+IR aligned)")
        if len(self.image_list) > 0:
            missing_ir = sum(1 for p in self.ir_list if not os.path.exists(p))
            if missing_ir > 0:
                print(f"  WARNING: {missing_ir} IR images not found, using RGB as fallback")

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, index):
        (rgb_img, ir_img), target = self.load_item(index)
        if self.transforms is not None:
            (rgb_img, ir_img), target, _ = self.transforms(rgb_img, ir_img, target, self)
        return (rgb_img, ir_img), target

    def load_item(self, index: int):
        img_path = self.image_list[index]
        ir_path = self.ir_list[index]

        rgb_image = Image.open(img_path).convert("RGB")

        if os.path.exists(ir_path):
            ir_image = Image.open(ir_path).convert("RGB")
        else:
            ir_image = rgb_image.copy()
            ir_image = ir_image.convert("L").convert("RGB")

        w, h = rgb_image.size

        boxes = []
        labels = []
        ann_path = self.label_list[index]
        if os.path.exists(ann_path):
            with open(ann_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(parts[0])
                    cx = float(parts[1]) * w
                    cy = float(parts[2]) * h
                    bw = float(parts[3]) * w
                    bh = float(parts[4]) * h

                    x1 = cx - bw / 2
                    y1 = cy - bh / 2
                    x2 = cx + bw / 2
                    y2 = cy + bh / 2

                    x1 = max(0, min(w, x1))
                    y1 = max(0, min(h, y1))
                    x2 = max(0, min(w, x2))
                    y2 = max(0, min(h, y2))

                    if x2 > x1 and y2 > y1:
                        boxes.append([x1, y1, x2, y2])
                        labels.append(cls_id)

        target = {}
        target["image_id"] = torch.tensor([index])
        target["image_path"] = img_path

        if len(boxes) > 0:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
        else:
            boxes = torch.zeros(0, 4, dtype=torch.float32)
            labels = torch.zeros(0, dtype=torch.int64)

        target["boxes"] = convert_to_tv_tensor(
            boxes, "boxes", box_format="xyxy", spatial_size=[h, w]
        )
        target["labels"] = labels
        target["area"] = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) if boxes.numel() > 0 else torch.zeros(0)
        target["iscrowd"] = torch.zeros(len(boxes), dtype=torch.int64)
        target["orig_size"] = torch.as_tensor([int(w), int(h)])

        return (rgb_image, ir_image), target


@register()
class VEDAIDetection(DetDataset):
    __inject__ = [
        "transforms",
    ]

    def __init__(
        self,
        img_folder: str,
        ann_folder: str,
        class_names: list = None,
        transforms: Optional[Callable] = None,
    ):
        self.img_folder = img_folder
        self.ann_folder = ann_folder
        self.transforms = transforms

        if class_names is None:
            class_names = VEDAI_CLASS_NAMES
        self.class_names = class_names
        self.num_classes = len(class_names)

        # Collect valid image-label pairs
        image_exts = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']
        self.image_list = []
        self.label_list = []

        for fname in sorted(os.listdir(img_folder)):
            name, ext = os.path.splitext(fname)
            if ext.lower() in image_exts:
                ann_path = os.path.join(ann_folder, name + '.txt')
                img_path = os.path.join(img_folder, fname)
                self.image_list.append(img_path)
                self.label_list.append(ann_path)

        print(f"Dataset loaded successfully.")

    def __len__(self):
        return len(self.image_list)

    def load_item(self, index: int):
        img_path = self.image_list[index]
        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        # Read YOLO format labels: class_id cx cy w_norm h_norm (normalized)
        boxes = []
        labels = []
        ann_path = self.label_list[index]
        if os.path.exists(ann_path):
            with open(ann_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(parts[0])
                    cx = float(parts[1]) * w
                    cy = float(parts[2]) * h
                    bw = float(parts[3]) * w
                    bh = float(parts[4]) * h

                    x1 = cx - bw / 2
                    y1 = cy - bh / 2
                    x2 = cx + bw / 2
                    y2 = cy + bh / 2

                    # Clamp to image boundaries
                    x1 = max(0, min(w, x1))
                    y1 = max(0, min(h, y1))
                    x2 = max(0, min(w, x2))
                    y2 = max(0, min(h, y2))

                    if x2 > x1 and y2 > y1:
                        boxes.append([x1, y1, x2, y2])
                        labels.append(cls_id)

        target = {}
        target["image_id"] = torch.tensor([index])
        target["image_path"] = img_path

        if len(boxes) > 0:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
        else:
            boxes = torch.zeros(0, 4, dtype=torch.float32)
            labels = torch.zeros(0, dtype=torch.int64)

        target["boxes"] = convert_to_tv_tensor(
            boxes, "boxes", box_format="xyxy", spatial_size=[h, w]
        )
        target["labels"] = labels
        target["area"] = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) if boxes.numel() > 0 else torch.zeros(0)
        target["iscrowd"] = torch.zeros(len(boxes), dtype=torch.int64)
        target["orig_size"] = torch.as_tensor([int(w), int(h)])

        return image, target
