import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalSummary(nn.Module):
    def __init__(self, chans):
        super().__init__()

        self.dense = nn.Conv2d(chans * 2, chans, 1)
    
    def forward(self, x):
        H, W = x.shape[2:4]

        if self.training:
            std, mean = torch.std_mean(x.unflatten(0, (-1, 2)), (1, 3, 4), keepdim=True)
            feature = self.dense(torch.cat((std, mean), 2)[:, 0])
            feature = feature.repeat_interleave(2, 0)
        else:
            std, mean = torch.std_mean(x, (2, 3), keepdim=True)
            feature = self.dense(torch.cat((std, mean), 1))

        feature = torch.tile(feature, (1, 1, H, W))
        return torch.cat((feature, x), 1)