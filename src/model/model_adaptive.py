import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F

from networks.convunet import make_net
from networks.adaptive_mixed import make_adaptive_net
from filters.gather_pyramid_temp import PartitioningPyramid
from bnmask import BNMask
from loss.milo_loss import MILOLoss as MILO
from util import dist_cat
from tonemap import log_filmic_luminance, log_filmic_channelwise
from collections import defaultdict

from noisebase.torch import backproject_pixel_centers

import numpy as np
from threading import Thread

def adaptive_sample_sum(x, count):
    count = count.int()

    sampled = torch.zeros_like(x[..., 0])
    for s in range(8):
        power_of_two = 1 << s
        mask = (count & power_of_two).bool().float()
        sampled += mask * x[..., s] * power_of_two
    
    return sampled

def hw_softmax(x):
    h, w = x.shape[2:4]
    x = F.softmax(x.flatten(2,3), 2).unflatten(2, (h, w)) * h * w
    return x

def normalize(x, eps = 1e-6):
    u = x.mean(1, keepdim=True)
    s = (x - u).pow(2).mean(1, keepdim=True)
    x = (x - u) / torch.sqrt(s + eps)
    return x

def PSNR(y, ref):
    return -10 * torch.log10(torch.mean((y - ref) ** 2))

LOG_MIN = 1e-5

class Model(L.LightningModule):
    def __init__(self, weight_net = 'l', adaptive_net = 'l', temporal_features = 32):
        super().__init__()
        self.automatic_optimization = False

        self.filter = PartitioningPyramid()
        self.temporal_features = temporal_features
        weight_ins = 13 + self.temporal_features
        weight_outs = self.filter.inputs.copy()
        weight_outs[0] += 3 + self.temporal_features + 1

        self.weight_predictor = make_net(weight_net, weight_ins, weight_outs)
        self.adaptive_net = make_adaptive_net(adaptive_net, 14 + self.temporal_features, 1 + self.temporal_features)
        self.feature_loss = MILO()
        self.mask = BNMask()
        self.temporal_weight = 1.25
        
    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), 
                                lr=5e-5,
                                betas=(0.8, 0.985),
                                weight_decay=0.02)
        
        sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=64, T_mult=2)

        return [opt], [sched]
    




    def step(self, x, temporal, budget, seed):

        #########
        # Setup #
        #########

        # Reproject temporal data

        grid = backproject_pixel_centers(
            x['g_motion'],
            as_grid=True
        )

        reprojected = F.grid_sample(
            temporal,
            grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False
        )

        prev_tonemapped = reprojected[:, :3]
        prev_output = reprojected[:, 3:6]
        prev_feature = reprojected[:, 6:]

        # Reshape budget from (N) to (N, 1, H, W)

        budget = budget[:, None, None, None].expand((-1, -1, x['reference'].shape[-2], x['reference'].shape[-1]))

        # Make genrator for random sampling

        rng = torch.Generator(device=self.device)
        rng.manual_seed(seed)

        ####################
        # Adaptive sampler #
        ####################

        sampler_feature = self.adaptive_net(torch.concat((
            prev_tonemapped,
            torch.log(budget),
            1.0 - 1.0 / (x['g_emission'] + 1.0),
            prev_feature,
            x['g_depth'],
            x['g_normal'],
            x['g_diffuse'],
        ), 1))

        density_map = sampler_feature[:, :1].float() # Full precision
        sampler_feature = sampler_feature[:, 1:]

        # Softmax
        if self.training:
            density_map = density_map.unflatten(0, (-1, 2)).transpose(1,2).flatten(2,3)
            density_map = hw_softmax(density_map)
            density_map = density_map.unflatten(2, (2, -1)).transpose(1,2).flatten(0,1)
        else:
            density_map = hw_softmax(density_map)
        
        # Scale to budget
        uniform_density = 0.125 * budget
        target_density = budget - uniform_density
        target_max_density = 255.99 - uniform_density
        density_map = density_map * target_density

        # Limit max density to 255.98
        # This needs to be differentiable, otherwise density map can explode
        max_density = density_map.amax(dim=(2, 3), keepdim=True)
        # Scale factor: we want 255.98 = mean + (max - mean) * scale
        # => scale = (255.98 - mean) / (max - mean)
        scale = (target_max_density - target_density) / (max_density - target_density + 1e-8)
        scale = scale.clip(min=0.0, max=1.0)  # Only shrink
        density_map = target_density + (density_map - target_density) * scale + uniform_density
        
        lower = torch.floor(density_map).detach()  # Integer part
        p = density_map - lower                    # Fractional part

        # Gradients of our gumbel estimator explode at small values of p
        # so we clip them to 0.01 while passing gradients through
        #
        # Yes, it's a bit of a hack. However;
        # At sub-1-spp we have a strict minimum density as seen above,
        # so this is part is only active between, say, 1.0 - 1.01 spp.
        # Thus, at over 1-spp, it shouldn't affect sampling quality.
        p = p + (p.clip(min=0.01) - p).detach()
        density_map = lower + p


        # Our linear gumbel-like estimator
        T = 10.0
        h = 2 * T / (2 * T - 1)

        u = self.mask(p, generator=rng)
        gumbel = h * T / p * (u + p - 1)
        gumbel = gumbel.clip(min=0.0, max=1.0 * h)

        sampled_mask = gumbel.detach() > 0.0

        # Helper function for sampling auxiliary data
        # We include the gbuffer as an extra sample
        # so the sampling network doesn't have to encode these
        # (future work: make this also differentiable)
        def sample_auxiliary(buffer, gbuffer):
            lower_buffer = adaptive_sample_sum(buffer[..., 1:], lower)
            sampled_buffer = (gbuffer + lower_buffer + buffer[..., 0] * sampled_mask) / (1.0 + lower + sampled_mask)
            return sampled_buffer

        lower_color = adaptive_sample_sum(x['color'][..., 1:], lower)
        holdout = x['holdout'] * gumbel
        emission = sample_auxiliary(x['emission'], x['g_emission'])

        color = (lower_color + holdout) / density_map + emission

        
        ############
        # Denoiser #
        ############

        feature = prev_feature + sampler_feature

        # Denoiser network
        weights = self.weight_predictor(torch.concat((
            torch.log(prev_output + 1.0),
            torch.log(color + 1.0),
            feature,
            sample_auxiliary(x['depth'], x['g_depth']),
            sample_auxiliary(x['normal'], x['g_normal']),
            sample_auxiliary(x['diffuse'], x['g_diffuse']),
        ), 1))

        gate = torch.sigmoid(weights[0][:, 0:1])

        denoiser_feature = weights[0][:, 1:self.temporal_features+1]
        weights[0] = weights[0][:, self.temporal_features+1:]

        albedo = 0.01 + 0.98 * torch.sigmoid(weights[0][:, :3].float())
        weights[0] = weights[0][:, 3:]

        # Recurrent connection
        feature = feature * gate + denoiser_feature # Gated skip
        feature = normalize(feature)

        output = self.filter(weights, color / albedo, prev_output, albedo)
        log_output = torch.log(output + LOG_MIN)

        # Uncomment for debug
        if not torch.all(torch.isfinite(output)):
            breakpoint()

        # Temporal data for next frame
        temporal = torch.concat((
            output,
            feature
        ), 1)


        debug = {
        }

        return log_output, temporal, grid, debug
    

    def temporal_init(self, x):
        shape = list(x['reference'].shape)
        shape[1] = 6 + self.temporal_features
        return torch.zeros(shape, dtype=x['reference'].dtype, device=x['reference'].device)

    def tonemap(self, x, sequence_seed, training = True):
        if not training:
            x = torch.exp(x)
            return torch.pow(x / (x + 1), 1/2.2)
            #return log_filmic_luminance(x)
        
        rng = torch.Generator(device=x.device)
        rng.manual_seed(sequence_seed)
        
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

    def loss(self, refs, preds, grid):
        prev_ref = F.grid_sample(
            refs[:, 0],
            grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False
        )

        prev_pred = F.grid_sample(
            preds[:, 0],
            grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False
        )

        diff_ref = refs[:, 1] - prev_ref
        diff_pred = preds[:, 1] - prev_pred

        mask = self.feature_loss.normalized_mask(preds[:, 1], refs[:, 1]).detach()
        prev_mask = self.feature_loss.normalized_mask(prev_pred, prev_ref).detach()

        temporal = torch.mean(torch.abs(diff_pred - diff_ref), dim=1)
        spatial = torch.mean(torch.abs(preds[:, 1] - refs[:, 1]) * mask, dim=1) + \
            torch.mean(torch.abs(prev_pred - prev_ref) * prev_mask, dim=1)
        
        distance = torch.maximum(temporal * self.temporal_weight, spatial)
        
        return torch.mean(distance)

    def bptt_step(self, x, batch_idx, training = True):
        if training:
            sequence_seed = np.random.default_rng([
                ord(c) for c in f'{self.trainer.current_epoch}-{x["file"][0]}'
            ]).integers(0, 2 ** 20)
        else:
            sequence_seed = np.random.default_rng([
                ord(c) for c in f'eval-{x["file"][0]}'
            ]).integers(0, 2 ** 20)
        sequence_seed = int(sequence_seed)
        
        frame_seed_1 = sequence_seed + batch_idx * 2
        frame_seed_2 = sequence_seed + batch_idx * 2 + 1

        rng = torch.Generator(device=self.device)
        rng.manual_seed(sequence_seed + 1)
        if training:
            budget = 10 ** torch.zeros_like(x['reference'][::2,0,0,0]).uniform_(-0.95, 0.6, generator=rng).repeat_interleave(2)
        else:
            budget = 10 ** torch.zeros_like(x['reference'][:,0,0,0]).uniform_(-0.95, 0.6, generator=rng)

        y_1, temporal, _   , _ = self.step(self.prev_x, self.temporal, budget, frame_seed_1)
        y_1 = self.tonemap(y_1, sequence_seed, training = training)
        temporal = torch.concat((y_1, temporal), 1)
        y_2, _       , grid, _ = self.step(x, temporal, budget, frame_seed_2)
        y_2 = self.tonemap(y_2, sequence_seed, training = training)

        ref_1 = self.tonemap(torch.log(self.prev_x['reference'] + LOG_MIN), sequence_seed, training = training)
        ref_2 = self.tonemap(torch.log(x['reference'] + LOG_MIN), sequence_seed, training = training)
        loss = self.loss(
            torch.stack((ref_1, ref_2), 1),
            torch.stack((y_1, y_2), 1),
            grid
        )
        
        self.prev_x = x
        self.temporal = temporal.detach()
        return loss, (y_2, ref_2)

    def training_step(self, x, batch_idx):
        loss = None

        if x['frame_index'] == 0:
            self.prev_x = x
            self.temporal = self.temporal_init(x)
            loss = None
        else:
            loss, _ = self.bptt_step(x, batch_idx, training = True)

        opt = self.optimizers()
        sch = self.lr_schedulers()

        if sch.get_last_lr()[0] == sch.base_lrs[0]:
            opt.optimizer.state = defaultdict(dict)
        
        step = self.current_epoch * self.trainer.num_training_batches + batch_idx
        opt.zero_grad()

        if loss is not None:
            self.manual_backward(loss)
            opt.step()

            self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        
        sch.step(step)
        return loss
    
    def validation_step(self, x, batch_idx):
        if x['frame_index'] == 0:
            self.prev_x = x
            self.temporal = self.temporal_init(x)
            return None
        
        loss, (y, ref) = self.bptt_step(x, batch_idx, training = False)
        
        if x['frame_index'] == 63:
            y_img = dist_cat(y).cpu().numpy()

            # Writing images can block the rank 0 process for a couple seconds
            # which often breaks distributed training so we start a separate thread
            Thread(target=self.save_images, args=(y_img, batch_idx, self.trainer.current_epoch)).start()
            
        self.log("val_loss", loss, on_epoch=True)
        self.log("val_psnr", PSNR(y, ref), on_epoch=True)
        return loss

    def test_step(self, x, budget):
        budget = torch.tensor([budget], device=x['reference'].device)
        y, temporal, grid, debug = self.step(x, self.temporal, budget, int(x['frame_index'][0][0,0]))
        self.temporal = temporal.detach()
        debug['output'] = y
        return debug

    def save_images(self, images, batch_idx, epoch):
        for i, image in enumerate(images):
            self.logger.experiment.add_image(f'denoised/{batch_idx}-{i}', image, epoch)
    
    def on_before_optimizer_step(self, optimizer):
      # Called AFTER unscaling, gradients are true magnitudes
      for net_name, net in [('adaptive', self.adaptive_net), ('weight', self.weight_predictor)]:
          grads = [p.grad.float().flatten() for p in net.parameters() if p.grad is not None]
          if grads:
              all_grads = torch.cat(grads)
              self.log(f"grad/{net_name}_norm", all_grads.norm(), on_step=True)
              self.log(f"grad/{net_name}_max", all_grads.abs().max(), on_step=True)

      scaler = getattr(self.trainer.precision_plugin, 'scaler', None)
      if scaler is not None:
          self.log("grad/scale", scaler.get_scale(), on_step=True)