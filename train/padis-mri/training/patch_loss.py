# ---------------------------------------------------------------
# Modified from:
# https://github.com/jasonhu4/PaDIS/blob/main/training/patch_loss.py
# ---------------------------------------------------------------

import numpy as np
import torch

import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
from torch_utils import persistence

@persistence.persistent_class
class Patch_EDMLoss:
    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=0.5):
        # print("We are using PATCH EDM")
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

    def pachify(self, images, patch_size, padding=None, sampling_maps=None):
        device = images.device
        batch_size, resolution = images.size(0), images.size(2)

        if padding is not None:
            # Note: If sampling_maps are present, they are spatially aligned with 'images'.
            # If 'images' are padded here, the maps must also be padded to match coordinates.
            padded = torch.zeros((images.size(0), images.size(1), images.size(2) + padding * 2,
                                  images.size(3) + padding * 2), dtype=images.dtype, device=device)
            padded[:, :, padding:-padding, padding:-padding] = images
            
            if sampling_maps is not None:
                padded_maps = torch.zeros((sampling_maps.size(0), sampling_maps.size(1) + padding * 2,
                                           sampling_maps.size(2) + padding * 2), dtype=sampling_maps.dtype, device=device)
                padded_maps[:, padding:-padding, padding:-padding] = sampling_maps
                sampling_maps = padded_maps
        else:
            padded = images

        h, w = padded.size(2), padded.size(3)
        th, tw = patch_size, patch_size
        
        # --- SAMPLING LOGIC ---
        if w == tw and h == th:
            # Full image training (patch size == image size)
            i = torch.zeros((batch_size,), device=device).long()
            j = torch.zeros((batch_size,), device=device).long()
        elif sampling_maps is not None:
            # SPECTRAL SAMPLING
            # Map shape: [Batch, H, W]
            # We need to sample top-left coordinates (i, j).
            # Valid range for i is [0, h - th]. Valid range for j is [0, w - tw].
            
            # 1. Crop map to valid sampling region for top-left corners
            valid_h = h - th + 1
            valid_w = w - tw + 1
            
            # Ensure we don't go out of bounds if map is smaller than patch for some reason
            valid_map = sampling_maps[:, :valid_h, :valid_w]
            
            # 2. Flatten for multinomial sampling
            # Shape: [Batch, valid_h * valid_w]
            flat_map = valid_map.reshape(batch_size, -1)
            
            # 3. Add epsilon to prevent all-zero probabilities (numerical stability)
            flat_map = flat_map + 1e-8
            
            # 4. Sample indices
            # indices shape: [Batch, 1]
            indices = torch.multinomial(flat_map, 1).squeeze(1)
            
            # 5. Convert back to (row, col)
            i = indices // valid_w
            j = indices % valid_w
            
        else:
            # UNIFORM SAMPLING (Legacy)
            i = torch.randint(0, h - th + 1, (batch_size,), device=device)
            j = torch.randint(0, w - tw + 1, (batch_size,), device=device)
        # ----------------------

        rows = torch.arange(th, dtype=torch.long, device=device) + i[:, None]
        columns = torch.arange(tw, dtype=torch.long, device=device) + j[:, None]
        padded = padded.permute(1, 0, 2, 3)
        padded = padded[:, torch.arange(batch_size)[:, None, None], rows[:, torch.arange(th)[:, None]],
                 columns[:, None]]
        padded = padded.permute(1, 0, 2, 3)

        x_pos = torch.arange(tw, dtype=torch.long, device=device).unsqueeze(0).repeat(th, 1).unsqueeze(0).unsqueeze(0).repeat(batch_size, 1, 1, 1)
        y_pos = torch.arange(th, dtype=torch.long, device=device).unsqueeze(1).repeat(1, tw).unsqueeze(0).unsqueeze(0).repeat(batch_size, 1, 1, 1)
        x_pos = x_pos + j.view(-1, 1, 1, 1)
        y_pos = y_pos + i.view(-1, 1, 1, 1)
        x_pos = (x_pos / (resolution - 1) - 0.5) * 2.
        y_pos = (y_pos / (resolution - 1) - 0.5) * 2.
        images_pos = torch.cat((x_pos, y_pos), dim=1)
        
        return padded, images_pos

    def __call__(self, net, images, patch_size, resolution, labels=None, augment_pipe=None, sampling_maps=None):
        # Pass sampling_maps into pachify
        images, images_pos = self.pachify(images, patch_size, sampling_maps=sampling_maps)

        rnd_normal = torch.randn([images.shape[0], 1, 1, 1], device=images.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2

        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        yn = y + n

        D_yn = net(yn, sigma, x_pos=images_pos, class_labels=labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss