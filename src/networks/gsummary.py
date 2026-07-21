import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalSummary(nn.Module):
    def __init__(self, chans):
        super().__init__()

        self.dense = nn.Conv2d(chans * 2, chans, 1)
    
    def forward(self, x):
        H, W = x.shape[2:4]

        std, mean = torch.std_mean(x, (2, 3), keepdim=True)
        feature = self.dense(torch.cat((std, mean), 1))

        feature = torch.tile(feature, (1, 1, H, W))
        return torch.cat((feature, x), 1)