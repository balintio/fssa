import torch
import math

LOG_FILMIC_SCALE = math.log(2)

def log_filmic(u, s, h):
    u = u * LOG_FILMIC_SCALE
    toe_mask = u < (s - 1)
    toe = (s / 2.0) * torch.exp((u + 1 - s) * toe_mask / s)

    linear = (1 + u) / 2.0
    linear_mask = u < (1.0 - h)

    shoulder = 1.0 - (h / 2.0) * torch.exp(-(u + h - 1) * (~linear_mask) / h)

    # piecewise
    return torch.where(
        toe_mask,
        toe,
        torch.where(linear_mask, linear, shoulder)
    )

def log_filmic_contrast(u, s, h):
    """
    Ratio R(u) = f'(u)/f(u) in the three regions:
      u <  s-1       → 1/s
      s-1 <= u < 1-h → 1/(1+u)
      u >= 1-h       → [0.5 e^{-(u+h-1)/h}] / [1 - (h/2) e^{-(u+h-1)/h}]
    """
    u = u * LOG_FILMIC_SCALE

    toe_ratio = 1.0 / s
    toe_mask = u < (s - 1)

    linear_ratio = 1.0 / (1.0 + u * (~toe_mask))
    linear_mask = u < (1.0 - h)

    E = torch.exp(-(u + h - 1) * (~linear_mask) / h)
    sh_ratio = (0.5 * E) / (1.0 - (h / 2.0) * E)

    out = torch.where(
        toe_mask,
        toe_ratio,
        torch.where(linear_mask, linear_ratio, sh_ratio)
    )

    return out * LOG_FILMIC_SCALE

def srgb_response(lin_rgb):
    linear_mask = lin_rgb <= 0.0031308

    return torch.where(
        linear_mask,
        12.92 * lin_rgb,
        # add linear_mask to avoid nan gradient during backprop
        1.055 * torch.pow(lin_rgb + linear_mask, 1/2.4) - 0.055
    )

def log_filmic_channelwise(log_rgb, exposure = 0.0, contrast = 1.1, saturation = 1.0, shadow = 0.6, highlight = 1.0):
    log_rgb = log_rgb + exposure * math.log(2)
    log_rgb = log_rgb * contrast
    log_mean = torch.mean(log_rgb, dim=1, keepdim=True)
    log_rgb = (log_rgb - log_mean) * saturation + log_mean
    lin_rgb = log_filmic(log_rgb, shadow, highlight)
    srgb = srgb_response(lin_rgb)
    return srgb

def log_filmic_luminance(log_rgb, exposure = 0.0, contrast = 1.1, saturation = 1.0, shadow = 0.6, highlight = 1.0):
    # adjustments
    log_rgb = log_rgb + exposure * math.log(2)
    log_rgb = log_rgb * contrast
    log_mean = torch.mean(log_rgb, dim=1, keepdim=True)
    log_rgb = (log_rgb - log_mean) * saturation + log_mean

    # compute log luminance with max trick
    offset = torch.max(log_rgb, dim=1, keepdim=True)[0]
    lin_rgb = torch.exp(log_rgb - offset)
    luminance_rgb = lin_rgb[:, 0:1, ...] * 0.2126 + lin_rgb[:, 1:2, ...] * 0.7152 + lin_rgb[:, 2:3, ...] * 0.0722
    luminance = torch.log(luminance_rgb) + offset

    contrast_compression = log_filmic_contrast(luminance, shadow, highlight)
    luminance = log_filmic(luminance, shadow, highlight)

    # multiply back color
    lin_rgb = lin_rgb * luminance / luminance_rgb

    # adjust saturation to compensate for contrast compression
    alpha = 1 - contrast_compression
    # clip unstable region
    unstable_mask = (luminance - 1e-4 < lin_rgb) & (lin_rgb < luminance + 1e-4)
    lin_rgb = torch.where(unstable_mask, luminance, lin_rgb)

    # clip oversaturated highlights
    # add unstable_mask to avoid division by zero during backprop
    alpha_min = torch.where(lin_rgb > luminance, (1 - lin_rgb) / (luminance - lin_rgb + unstable_mask), -torch.inf)
    alpha_min = torch.max(alpha_min, dim=1, keepdim=True)[0]
    alpha = torch.maximum(alpha_min, alpha)

    # clip oversaturated shadows
    alpha_min = torch.where(lin_rgb < luminance, -lin_rgb / (luminance - lin_rgb + unstable_mask), -torch.inf)
    alpha_min = torch.max(alpha_min, dim=1, keepdim=True)[0]
    alpha = torch.maximum(alpha_min, alpha)

    # apply luminance preserving saturation adjustment
    lin_rgb = lin_rgb + alpha * (luminance - lin_rgb)
    # encode to sRGB (gamma correct including linear part)
    srgb = srgb_response(lin_rgb)
    return srgb

def random_tonemap(x, seed = None, training = True):
    if not training:
        x = torch.exp(x)
        return torch.pow(x / (x + 1), 1/2.2)
        #return log_filmic_luminance(x)
    
    if seed is None:
        rng = None
    else:
        rng = torch.Generator(device=x.device)
        rng.manual_seed(seed)
    
    exposure = torch.zeros_like(x[:,0:1,0:1,0:1]).uniform_(-0.5, 0.5, generator=rng)
    contrast = torch.zeros_like(x[:,0:1,0:1,0:1]).uniform_(0.75, 1.25, generator=rng)
    saturation = torch.zeros_like(x[:,0:1,0:1,0:1]).uniform_(0.75, 1.25, generator=rng)
    shadow = torch.zeros_like(x[:,0:1,0:1,0:1]).uniform_(0.5, 1.0, generator=rng)
    highlight = torch.zeros_like(x[:,0:1,0:1,0:1]).uniform_(0.5, 1.0, generator=rng)

    x1 = log_filmic_luminance(x, exposure, contrast, saturation, shadow, highlight)
    x2 = log_filmic_channelwise(x, exposure, contrast, saturation, shadow, highlight)

    choose = torch.zeros_like(x[:,0:1,0:1,0:1]).uniform_(0.0, 1.0, generator=rng)
    x = torch.where(choose < 0.5, x1, x2)

    return x

def ACES(x):
    """
    PyTorch implementation of the ACES RRT+ODT tone‐mapping curve.
    Expects x shaped (B,3,H,W) or (3,H,W); channels on dim=1 or dim=0.
    """
    # ensure float tensor on correct device
    device = x.device
    dtype = x.dtype

    # ACES input and output matrices
    ACESInputMat = torch.tensor([
        [0.59719, 0.35458, 0.04823],
        [0.07600, 0.90834, 0.01566],
        [0.02840, 0.13383, 0.83777],
    ], dtype=dtype, device=device)

    ACESOutputMat = torch.tensor([
        [ 1.60475, -0.53108, -0.07367],
        [-0.10208,  1.10813, -0.00605],
        [-0.00327, -0.07276,  1.07602],
    ], dtype=dtype, device=device)

    # 1) apply ACES input color transform
    #    out[c_out] = sum_c_in ACESInputMat[c_out, c_in] * x[c_in]
    x = torch.einsum('ji,bihw->bjhw', ACESInputMat, x)

    # 2) RRT + ODT curve fit
    a = x * (x + 0.0245786) - 0.000090537
    b = x * (0.983729 * x + 0.4329510) + 0.238081
    x = a / b

    # 3) apply ACES output color transform
    x = torch.einsum('ji,bihw->bjhw', ACESOutputMat, x)
    x = x.clamp(0.0, 1.0) ** (1.0/2.2)

    return x