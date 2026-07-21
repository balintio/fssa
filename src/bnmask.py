import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
from PIL import Image

class BNMask(nn.Module):
    def __init__(self):
        super().__init__()
        mask = np.array(Image.open('src/dither_mask.png'), dtype=np.float32)[:,:,0]
        mask = mask + np.random.rand(*mask.shape).astype(np.float32)
        mask = mask / 256

        mask = torch.tensor(mask, dtype=torch.float32)
        self.register_buffer('mask', mask)

    def forward(self, p, generator=None):
        offset_i = torch.randint(0, self.mask.shape[0], p.shape[0:1], device=p.device, generator=generator)
        offset_j = torch.randint(0, self.mask.shape[1], p.shape[0:1], device=p.device, generator=generator)

        grid_i, grid_j = torch.meshgrid(
            torch.arange(0, p.shape[2], device=p.device),
            torch.arange(0, p.shape[3], device=p.device),
            indexing='ij'
        )

        i = torch.remainder(offset_i[..., None, None] + grid_i, self.mask.shape[0])
        j = torch.remainder(offset_j[..., None, None] + grid_j, self.mask.shape[1])

        mask = self.mask[i, j][:, None]
        return mask