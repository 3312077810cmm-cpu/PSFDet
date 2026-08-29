"""
Dual-stream transforms for synchronized RGB/IR augmentation.
Ensures both modalities undergo identical random transformations.
"""
import random
import numpy as np
import torch

from ...core import register
from .container import Compose


@register()
class DualCompose:
    """
    Applies the same Compose pipeline to both RGB and IR images.
    Uses identical random seeds to ensure synchronized augmentation.
    """
    def __init__(self, ops, policy=None):
        self.compose = Compose(ops, policy)

    def __call__(self, rgb, ir, target, dataset=None):
        # Save random states
        torch_state = torch.get_rng_state()
        np_state = np.random.get_state()
        py_state = random.getstate()

        # Apply to RGB
        rgb_img, target_out, _ = self.compose(rgb, target, dataset)

        # Restore random states for IR - ENSURES ALIGNMENT
        torch.set_rng_state(torch_state)
        np.random.set_state(np_state)
        random.setstate(py_state)

        # Apply identical transforms to IR
        ir_img, _, _ = self.compose(ir, target, dataset)

        return (rgb_img, ir_img), target_out, None
