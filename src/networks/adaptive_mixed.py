import torch
import torch.nn as nn
import torch.nn.functional as F

from .gsummary_mixed import GlobalSummary

def reversedl(it):
    return list(reversed(list(it)))

def make_adaptive_net(size, in_chans, out_chans):
    if size == 'l':
        return AdaptiveNet(in_chans, out_chans)
    if size == 'm':
        return AdaptiveNet(in_chans, out_chans, [
            (64, 64), 
            (64, 96), 
            (96, 128), 
            (128, 192), 
            (192, 256),
            (256, 'GS', 256)
        ])
    if size == 's':
        return SmallAdaptiveNet(in_chans, out_chans)

class AdaptiveNet(nn.Module):
    def __init__(self,
                 in_chans,
                 out_chans,
                 dims_and_depths=[
                    (96, 96), 
                    (96, 128), 
                    (128, 192), 
                    (192, 256), 
                    (256, 384),
                    (512, 'GS', 384)
                 ],
                 pool=F.max_pool2d):
        super().__init__()
        
        self.pool = pool

        self.ds_path = nn.ModuleList()
        prev_dim = in_chans

        for dims in dims_and_depths:
            layers = []

            for dim in dims:
                if dim == 'GS':
                    layers.append(GlobalSummary(prev_dim))
                    layers.append(nn.LeakyReLU(0.3))
                    prev_dim = prev_dim * 2
                else:
                    layers.append(nn.Conv2d(prev_dim, dim, 3, padding='same'))
                    layers.append(nn.LeakyReLU(0.3))
                    prev_dim = dim

            self.ds_path.append(nn.Sequential(*layers))
        
        self.us_path = nn.ModuleList()

        for dims in reversedl(dims_and_depths)[1:]:
            layers = []
            layers.append(nn.Conv2d(prev_dim + dims[-1], dims[-1], 3, padding='same'))
            layers.append(nn.LeakyReLU(0.3))
            prev_dim = dims[-1]

            for dim in reversedl(dims)[1:]:
                layers.append(nn.Conv2d(prev_dim, dim, 3, padding='same'))
                layers.append(nn.LeakyReLU(0.3))
                prev_dim = dim
            
            self.us_path.append(nn.Sequential(*layers))
        
        self.out_conv = nn.Conv2d(dims_and_depths[0][0], out_chans, 1)
        
        for m in self.ds_path:
          m.compile()
        
        for m in self.us_path:
          m.compile()
        
    def forward(self, x):
        skips = []

        for stage in self.ds_path:
            x = stage(x)
            skips.append(x)
            x = self.pool(x, 2)
        
        x = skips[-1]

        for stage, (i, skip) in zip(self.us_path, reversedl(enumerate(skips))[1:]):
            x = torch.cat((F.interpolate(x, scale_factor=2), skip), 1)
            x = stage(x)
        
        x = self.out_conv(x)
        return x