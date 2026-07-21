import torch
import torch.nn as nn
import torch.nn.functional as F

def gather(img, kernel, size):
    h = img.shape[2]
    w = img.shape[3]
    total = torch.zeros_like(img)

    img = F.pad(img, [(size - 1) // 2] * 4)

    for i in range(size):
        for j in range(size):
            total += img[:, :, i:i+h, j:j+w] * kernel[:, i*size+j, None, :, :]
    
    return total

def upscale(img, kernel):
    big = F.interpolate(img, scale_factor = 2)

    values = torch.stack((
        F.pad(big[..., :-1, :-1], (1,0,1,0)),
        F.pad(big[..., :-1, 1:], (0,1,1,0)),
        F.pad(big[..., 1:, 1:], (0,1,0,1)),
        F.pad(big[..., 1:, :-1], (1,0,0,1)),
    ), 1)

    return torch.sum(values * kernel[:, :, None], 1)

class PartitioningPyramid():
    def __init__(self, K = 5):
        self.K = K
        self.inputs = [29 + 25] + [29 for i in range(K-2)] + [25]

    def __call__(self, weights, rendered, previous, albedo = None):
        i = self.K-1
        denoised = gather(
            F.avg_pool2d(rendered, 2 ** i, 2 ** i),
            F.softmax(weights[i][:, 0:25].float(), 1),
            5
        )

        for i in reversed(range(1, self.K - 1)):
            w = F.softmax(weights[i][:, 0:29].float(), 1)
            denoised = (
                gather(
                    F.avg_pool2d(rendered, 2 ** i, 2 ** i),
                    w[:, 0:25],
                    5
                ) + upscale(
                    denoised,
                    w[:, 25:29]
                )
            )

        w = F.softmax(weights[0][:, 0:54].float(), 1)
        denoised = (
            gather(
                rendered,
                w[:, 0:25],
                5
            ) + upscale(
                denoised,
                w[:, 25:29]
            )
        )
        previous = gather(
            previous,
            w[:, 29:54],
            5
        )

        if albedo is not None: # Remodulate albedo if needed
            denoised = denoised * albedo

        return denoised + previous