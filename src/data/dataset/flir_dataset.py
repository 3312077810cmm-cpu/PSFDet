"""
FLIR ADAS Dataset (VOC XML labels, dual-stream RGB + IR aligned)

Supports the FLIR aligned RGB-IR dataset where:
- RGB images:   FLIR_XXXXX_RGB.jpg  (in JPEGImages/)
- IR  images:   FLIR_XXXXX_PreviewData.jpeg  (in JPEGImages/)
- Annotations:  FLIR_XXXXX_PreviewData.xml  (in Annotations/, VOC format)
- Pair lists:   align_train.txt / align_validation.txt (IR basenames, no extension)

Class set: ['car', 'person', 'bicycle'] (3 classes, FLIR free version)
"""

import os
import xml.etree.ElementTree as ET
from typing import Callable, Optional

import torch
from PIL import Image

from ...core import register
from .._misc import convert_to_tv_tensor
from ._dataset import DetDataset


FLIR_CLASS_NAMES = ['car', 'person', 'bicycle']

# Category name -> contiguous id for the 3-class FLIR subset
_NAME2ID = {n: i for i, n in enumerate(FLIR_CLASS_NAMES)}


@register()
class FLIRDualDetection(DetDataset):
    """FLIR Dual-Stream Detection Dataset (RGB + IR aligned, VOC XML labels).

    Uses the align_{train,validation}.txt pair lists to determine which IR
    samples belong to each split. RGB counterpart is found by replacing
    '_PreviewData' with '_RGB' in the basename.
    """
    __inject__ = ["transforms"]

    def __init__(
        self,
        img_folder: str,
        ann_folder: str,
        pair_list: str,
        class_names: list = None,
        transforms: Optional[Callable] = None,
    ):
        self.img_folder = img_folder
        self.ann_folder = ann_folder
        self.transforms = transforms

        if class_names is None:
            class_names = FLIR_CLASS_NAMES
        self.class_names = class_names
        self.num_classes = len(class_names)

        # Read pair list (each line: FLIR_XXXXX_PreviewData, no extension)
        self.image_list = []  # RGB paths
        self.ir_list = []     # IR paths
        self.label_list = []  # XML paths

        if pair_list and os.path.exists(pair_list):
            with open(pair_list, 'r') as f:
                basenames = [ln.strip() for ln in f if ln.strip()]
        else:
            # Fallback: scan Annotations folder
            basenames = []
            for fname in sorted(os.listdir(ann_folder)):
                if fname.endswith('.xml'):
                    basenames.append(os.path.splitext(fname)[0])

        for base in basenames:
            # base = "FLIR_XXXXX_PreviewData"
            # IR  = FLIR_XXXXX_PreviewData.jpeg
            # RGB = FLIR_XXXXX_RGB.jpg
            rgb_base = base.replace('_PreviewData', '_RGB')
            rgb_path = os.path.join(img_folder, rgb_base + '.jpg')
            ir_path = os.path.join(img_folder, base + '.jpeg')
            ann_path = os.path.join(ann_folder, base + '.xml')

            # Skip if RGB missing (FLIR free version has some IR-only)
            if not os.path.exists(rgb_path):
                continue
            if not os.path.exists(ir_path):
                continue
            if not os.path.exists(ann_path):
                continue

            self.image_list.append(rgb_path)
            self.ir_list.append(ir_path)
            self.label_list.append(ann_path)

        print(f"FLIR Dual dataset loaded: {len(self.image_list)} samples (RGB+IR aligned)")

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, index):
        (rgb_img, ir_img), target = self.load_item(index)
        if self.transforms is not None:
            (rgb_img, ir_img), target, _ = self.transforms(rgb_img, ir_img, target, self)
        return (rgb_img, ir_img), target

    def load_item(self, index: int):
        rgb_path = self.image_list[index]
        ir_path = self.ir_list[index]
        ann_path = self.label_list[index]

        rgb_image = Image.open(rgb_path).convert("RGB")
        ir_image = Image.open(ir_path).convert("RGB")

        w, h = rgb_image.size

        # Parse VOC XML
        boxes = []
        labels = []
        try:
            tree = ET.parse(ann_path)
            root = tree.getroot()
            for obj in root.findall('object'):
                name = obj.find('name').text.strip().lower()
                if name not in _NAME2ID:
                    continue  # skip classes outside our 3-class subset
                cls_id = _NAME2ID[name]
                bndbox = obj.find('bndbox')
                if bndbox is None:
                    continue
                x1 = float(bndbox.find('xmin').text)
                y1 = float(bndbox.find('ymin').text)
                x2 = float(bndbox.find('xmax').text)
                y2 = float(bndbox.find('ymax').text)

                # Clamp to image bounds
                x1 = max(0, min(w, x1))
                y1 = max(0, min(h, y1))
                x2 = max(0, min(w, x2))
                y2 = max(0, min(h, y2))

                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])
                    labels.append(cls_id)
        except Exception as e:
            print(f"WARNING: Failed to parse {ann_path}: {e}")

        target = {}
        target["image_id"] = torch.tensor([index])
        target["image_path"] = rgb_path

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
        target["orig_size"] = torch.as_tensor([int(w), int(h)])
        target["area"] = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) if boxes.numel() > 0 else torch.zeros(0)
        target["iscrowd"] = torch.zeros(len(boxes), dtype=torch.int64)

        return (rgb_image, ir_image), target
