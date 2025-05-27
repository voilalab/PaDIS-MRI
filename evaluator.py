import os
import re
import sys
import pickle
import random
import itertools
import threading
import numpy as np
import torch
import dnnlib
import tqdm
import time
import argparse
from pathlib import Path
from PIL import Image
import csv
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

from inverse_operators import *
from denoise_padding import denoisedFromPatches, getIndices
from inverse_nodist_mri_DIFF_SEED import fftmod, makeFigures
import json

random.seed(123)
torch.manual_seed(123)
np.random.seed(123)

torch.set_printoptions(profile="full")

def dps2(net, latents, latents_pos, inverseop, measurement=None, randn_like=torch.randn_like, num_steps=100,
        clean=None, sigma_min=0.003, sigma_max=10.0, rho=7, zeta=3.0, pad=64, psize=64,
        S_churn=0, S_min=0, S_max=float('inf'), S_noise=1, verbose=False, save_dir=None, tag=None):
    """
    Diffusion-based reconstruction for MRI (patch‐based DPS).
    We’ve replaced the measurement‐consistency update with the SSE‑based likelihood gradient.
    """
    net.eval()
    w = latents.shape[-1]
    patches = w // psize + 1
    spaced = np.linspace(0, (patches - 1) * psize, patches, dtype=int)
    noisypsnr, denoisedpsnr, noisyssim, denoisedssim, noisynrmse, denoisednrmse = 0, 0, 0, 0, 0, 0
    if verbose: print(f"True image width (w): {w}")
    if verbose: print(f"Number of patches: {patches}, spaced indices: {spaced}")

    x_init = inverseop.adjoint(measurement).detach()
    if verbose: print(f"Shape of x_init (before padding): {x_init.shape}")

    step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
    t_steps = (sigma_max ** (1/rho) + step_indices / (num_steps - 1) *
            (sigma_min ** (1/rho) - sigma_max ** (1/rho))) ** rho
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

    # print(t_steps)
    x = torch.nn.functional.pad(x_init, (pad, pad, pad, pad), "constant", 0) #complex

    for i, (t_cur, t_next) in tqdm.tqdm(enumerate(zip(t_steps[:-1], t_steps[1:])), total=len(t_steps)-1):
        if verbose: print(f"\n--- Diffusion step {i+1}/{num_steps} ---")
        alpha = 0.5 * t_cur ** 2

        for j in range(10):
            if verbose: print(10*i +  j)
            indices = getIndices(spaced, patches, pad, psize)

            x = x.detach().requires_grad_(True)
            
            # VE Noise injection
            # print(f"t_cur: {t_cur}")
            x_noisy = x + (t_cur * randn_like(x))
            x_real_noisy = torch.view_as_real(x_noisy.squeeze(1)).permute(0, 3, 1, 2)
            
            # Model call
            D_real = denoisedFromPatches(net, x_real_noisy, t_cur, latents_pos, None, indices, t_goal=0, wrong=False)

            # score function calculation
            D_cplx = torch.complex(D_real[:, 0], D_real[:, 1]).unsqueeze(1)
            score = (D_cplx - x) / t_cur ** 2
            if verbose: print(f"    Score computed with shape: {score.shape}")

            # ─── SSE-based likelihood gradient (whole-image style) ───
            # build the complex crop just as before
            cropped_x0hat = D_real if pad == 0 else D_real[:, :, pad:pad+w, pad:pad+w]

            # forward + residual
            Ax = inverseop.forward(cropped_x0hat)           # complex
            residual = measurement - Ax
            residual_flat = residual.reshape(x.shape[0], -1)
            sse_ind = torch.norm(residual_flat, dim=-1)**2
            sse = torch.sum(sse_ind)
            
            # grad_cropped = -2 * inverseop.adjoint(residual)
            # likelihood_grad = torch.nn.functional.pad(grad_cropped,
            #                               (pad, pad, pad, pad),
            #                               mode='constant',
            #                               value=0)

            # gradient of SSE w.r.t. x_cplx
            likelihood_grad = torch.autograd.grad(outputs=sse, inputs=x)[0]

            # measurement‐consistency update
            x = x - (zeta / torch.sqrt(sse_ind)[:, None, None, None]) * likelihood_grad

            # diffusion step 
            if i < num_steps - 1:
                x = x + (alpha/2) * score + torch.sqrt(alpha) * randn_like(x)
            else:
                x = x + (alpha/2) * score

            if verbose: print(f"    After diffusion update, x L2 norm: {torch.linalg.norm(x).item():.4f}")

        if i == num_steps -1 and save_dir is not None: 
            noisypsnr, denoisedpsnr, noisyssim, denoisedssim, noisynrmse, denoisednrmse = makeFigures(x_init.squeeze(1), x[:, :, pad:pad+w, pad:pad+w].detach().squeeze(1), clean.squeeze(1), i, save_dir, tag)

    return x[:, :, pad:pad+w, pad:pad+w].detach().squeeze(1), noisypsnr, denoisedpsnr, noisyssim, denoisedssim, noisynrmse, denoisednrmse


@torch.no_grad()
def dps_uncond(
    net,
    batch_size=1,
    resolution=384,
    psize=96,
    pad=96,
    num_steps=50,
    sigma_min=0.003,
    sigma_max=10.0,
    rho=7,
    device='cuda',
    randn_like=torch.randn_like,
):
    net.eval()

    #--- init ---
    shape = (batch_size, 1, resolution, resolution)
    x = sigma_max * randn_like(torch.zeros(shape, dtype=torch.complex64, device=device))
    if pad>0:
        x = F.pad(x, (pad, pad, pad, pad), 'constant', 0)

    #--- schedule ---
    idx = torch.arange(num_steps, dtype=torch.float64, device=device)
    t_steps = (sigma_max**(1/rho) +
               idx/(num_steps-1)*(sigma_min**(1/rho)-sigma_max**(1/rho))
              )**rho
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros(1, dtype=torch.float64, device=device)])

    #--- positional grid (if your model needs it) ---
    R = resolution + 2*pad
    x_lin = torch.linspace(-1,1,R,device=device)
    y_lin = torch.linspace(-1,1,R,device=device)
    x_pos = x_lin.view(1,-1).repeat(R,1)
    y_pos = y_lin.view(-1,1).repeat(1,R)
    latents_pos = torch.stack([x_pos,y_pos],dim=0).unsqueeze(0)  # [1,2,R,R]

    patches = (resolution//psize)+1
    spaced = np.linspace(0,(patches-1)*psize,patches,dtype=int)

    #--- VE-DPS loop (no measurement term) ---
    for i,(t_cur,t_next) in enumerate(zip(t_steps[:-1],t_steps[1:])):
        print(i)
        alpha = 0.5 * t_cur**2
        for _ in range(4):     # same inner loops as dps2
            x = x.detach().requires_grad_(True)

            # 1) VE noise injection
            eps = randn_like(x)
            x_noisy = x + t_cur * eps

            # 2) denoise patches
            xr = torch.view_as_real(x_noisy.squeeze(1)).permute(0,3,1,2)
            D_real = denoisedFromPatches(net, xr, t_cur, latents_pos, None,
                                         getIndices(spaced,patches,pad,psize),
                                         t_goal=0, wrong=False)
            D_cplx = torch.complex(D_real[:,0], D_real[:,1]).unsqueeze(1)

            # 3) score
            score = (D_cplx - x) / (t_cur**2)

            # 4) diffusion update
            if i < num_steps-1:
                x = x + (alpha/2)*score + torch.sqrt(alpha)*randn_like(x)
            else:
                x = x + (alpha/2)*score

    if pad>0:
        x = x[:,:,pad:-pad,pad:-pad]
    return x.detach()



def dps_edm(
    net,
    measurement,      # [B,1,H,W], complex
    clean,            # [B,1,H,W], complex (for logging)
    inverseop,        # has .forward(real→k‑space) and .adjoint(k‑space→image)
    num_steps=1040,
    sigma_min=0.003,
    sigma_max=10.0,
    rho=7,
    zeta=3.0,         # measurement‐step size
    device='cuda',
    randn_like=torch.randn_like,
    verbose=False,
    save_dir=None,
    tag=None,
):  
    print(zeta)
    print(num_steps)
    x_init = inverseop.adjoint(measurement).to(device)        # complex [B,1,H,W]
    x = x_init.clone()
    
    inner_loops = 10
    num_patch_steps = num_steps // inner_loops
    
    # idx_patch = torch.arange(num_patch_steps, dtype=torch.float64, device=device)
    # sig_patch = (sigma_max**(1/rho) +
    #             idx_patch/(num_patch_steps-1)*(sigma_min**(1/rho)-sigma_max**(1/rho))
    #             )**rho 
    
    # sig_rep = sig_patch.repeat_interleave(inner_loops)
    # sig_rep = net.round_sigma(sig_rep)
    # t_steps   = torch.cat([sig_rep, torch.zeros(1, dtype=torch.float64, device=device)])  # [1041]
    # print(t_steps)
    idx   = torch.arange(num_steps, dtype=torch.float64, device=device)
    t_steps  = (sigma_max**(1/rho) +
             idx/(num_steps-1)*(sigma_min**(1/rho)-sigma_max**(1/rho))
            )**rho                              # [N]
    t_steps = torch.cat([t_steps, torch.zeros(1, dtype=torch.float64, device=device)])  # t_N=0
    noisypsnr, denoisedpsnr, noisyssim, denoisedssim, noisynrmse, denoisednrmse = 0, 0, 0, 0, 0, 0

    # 3) main Euler‐Maruyama loop
    for i in tqdm.tqdm(range(num_steps)):
        t_cur = t_steps[i].float()
        t_next = t_steps[i+1].float()
        alpha = 0.5 * t_cur**2
        # alpha = 0.5 * (t_cur**2 - t_next**2)

        # a single inner iteration per σ (you can raise to >1 if you like)
        x = x.detach().requires_grad_(True)

        # ─── pre‐denoiser VE noise kick ───
        x_noisy = x + t_cur * randn_like(x)

        # Model call
        x_real = torch.view_as_real(x_noisy.squeeze(1)).permute(0,3,1,2)
        den_real = net(x_real, t_cur)     # [B,2,H,W]
        
        # Score function calculation
        den_cplx = torch.complex(den_real[:,0], den_real[:,1]).unsqueeze(1)
        score = (den_cplx - x) / (t_cur**2)

        # measurement‐consistency (DPS‐style)
        Ax = inverseop.forward(den_real)
        residual     = measurement - Ax
        sse   = torch.sum(torch.abs(residual).view(residual.shape[0], -1)**2, dim=1)  # [B]
        
        # gradient of SSE w.r.t. x_cplx
        grad_l  = torch.autograd.grad(outputs=sse, inputs=x)[0]

        # measurement‐consistency update
        x_mid = x + (alpha/2) * score - (zeta / torch.sqrt(sse)[:,None,None,None]) * grad_l

        # ─── diffusion step ───
        if i < num_steps-1:
            x = x_mid + torch.sqrt(alpha) * randn_like(x_mid)
        else:
            x = x_mid
        
        # print(i)
        # if verbose: print(f"    After diffusion update, x L2 norm: {torch.linalg.norm(x).item():.4f}")
        
        if save_dir is not None and i == num_steps-1:
            noisypsnr, denoisedpsnr, noisyssim, denoisedssim, noisynrmse, denoisednrmse = makeFigures(
                                                                                                x_init.squeeze(1),
                                                                                                x.squeeze(1).detach(),
                                                                                                clean.squeeze(1),
                                                                                                i,
                                                                                                save_dir,
                                                                                                tag)
    
    return x.detach(), noisypsnr, denoisedpsnr, noisyssim, denoisedssim, noisynrmse, denoisednrmse


@torch.no_grad()
def dps_uncond_edm(
    net,
    batch_size=1,
    resolution=384,
    num_steps=96,
    sigma_min=0.003,
    sigma_max=10.0,
    rho=7,
    device='cuda',
    randn_like=torch.randn_like,
):
    """
    Unconditional generation using a plain EDM model trained on full images (no patching).
    """

    # 1) initialize noise
    shape = (batch_size, net.img_channels, resolution, resolution)
    x = sigma_max * randn_like(torch.empty(shape, device=device))

    # 2) build noise schedule
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=device)
    t_steps = (
        sigma_max ** (1/rho)
        + (step_indices / (num_steps - 1)) * (sigma_min ** (1/rho) - sigma_max ** (1/rho))
    ) ** rho
    # append final zero
    t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])

    # 3) Euler–Maruyama loop
    for t_cur, t_next in zip(t_steps[:-1], t_steps[1:]):
        sigma = t_cur.float()
        dt = (t_next - t_cur).float()

        # score estimate via denoising network
        denoised = net(x, sigma)       # [B,C,H,W]
        score    = (x - denoised) / sigma  # [B,C,H,W]

        # Euler update
        x = x + score * dt

    x = x.squeeze(0)
    real = x[0]
    imag = x[1]
    complex = torch.complex(real, imag)
    return complex




class DPSHyperEvaluator:
    def __init__(
        self,
        model,
        mask_select: int,
        val_dir: str,
        image_size: int,
        pad: int,
        psize: int,
        val_count: int = 100,
        seed: int = 123,
    ):
        """
        model: trained diffusion model (ema)
        inverseop: MRI inverse operator instance
        val_dir: directory containing validation .pt files
        image_size: size of GT images (e.g. 384)
        pad, psize: DPS2 padding & patch sizes
        val_count: number of validation volumes to use
        """
        self.model = model.eval()
        self.image_size = image_size
        self.pad = pad
        self.psize = psize
        self.mask_select = mask_select
        self.inverseop = InverseOperator(self.image_size)
        self.device = torch.device('cuda')

        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)

        all_indices = list(range(266))
        self.val_indices = sorted(random.sample(all_indices, val_count))
        #self.val_indices = [208]
        # print(len(self.val_indices))
        # self.val_indices = all_indices
        print(self.val_indices)
        self.val_dir = val_dir
        self.R_levels = list(range(2,11))
        
        self._build_latents_and_pos()

    def _load_sample(self, idx: int, seed_ind: int=None):
        data = torch.load(os.path.join(self.val_dir, f"sample_{idx}.pt"))
        gt = data['gt'][None,None,...].cuda()
        # mask_id = mask_override if mask_override else self.mask_select
        s_maps = fftmod(data['s_map'])[None,...].cuda()
        fs_ksp = fftmod(data['ksp'])[None,...].cuda()
        mask_str = f"mask_{self.mask_select}"
        print(f"mask_select: {self.mask_select}")
        if seed_ind is not None:
            masks_tensor = data['masks']
            r_idx = self.R_levels.index(self.mask_select)
            mask2d = masks_tensor[r_idx, seed_ind]
            mask = mask2d.unsqueeze(0).cuda()
        else:
            mask = data[mask_str][None,...].cuda()
            
        ksp = mask * fs_ksp
        mri_inf_utils = MRI_utils(maps=s_maps, mask=mask)
        
        return ksp, gt, mri_inf_utils
    
    
    def _build_latents_and_pos(self, pad_override=None):
        """(Re)build the `self.latents` and `self.latents_pos` tensors
           whenever `psize` or `pad` (or image_size) change."""
           
        pad = pad_override if pad_override is not None else self.pad
        self.latents = torch.randn(
            [1, 1, self.image_size, self.image_size],
            device=self.device
        )

        # positional grid runs from -(1,1) to + (1,1) over the padded resolution:
        resolution = self.image_size + 2*pad
        x = torch.linspace(-1, 1, resolution, device=self.device)
        y = torch.linspace(-1, 1, resolution, device=self.device)
        x_pos = x.view(1, -1).repeat(resolution, 1)
        y_pos = y.view(-1, 1).repeat(1, resolution)
        pos = torch.stack([x_pos, y_pos], dim=0)  # [2, R, R]
        self.latents_pos = pos.unsqueeze(0)       # [1,2,R,R]

    
    def dps_edm_wrapper(self, inverse_op, measurement, clean, zeta, num_steps, save_dir=None, tag=None):
        if measurement is None:
            recon = dps_uncond_edm(
                net=self.model,
                batch_size=1,
                resolution=self.image_size,
                num_steps=num_steps,
                sigma_min=0.003,
                sigma_max=10.0,
                rho=7,
                device=self.device,
                randn_like=torch.randn_like,
            )
            
            # print(f"recon shape: {recon.shape}")
            recon_cpu = recon.cpu()
            mag = torch.abs(recon_cpu.squeeze(0).squeeze(0)).numpy()
            # print(f"recon shape: {mag.shape}")
            mag_clip = np.clip(mag, 0, 1)
            return mag_clip, 0, 0, 0, 0, 0, 0
        else:
            recon, a, b, c, d, e, f = dps_edm(
                                        net=self.model,
                                        measurement=measurement,
                                        clean=clean,
                                        inverseop=inverse_op,
                                        num_steps=10*num_steps,
                                        zeta=zeta,
                                        save_dir=save_dir,
                                        tag=tag
                                        )

            return recon, a, b, c, d, e, f
    

    def dps2_wrapper(self, inverse_op, measurement, clean, zeta, pad, psize, num_steps, save_dir=None, tag=None):
        """
        Thin interface to raw DPS2 implementation. Returns reconstructed tensor [1,1,H,W].
        """
        # assume `raw_dps2` is imported from your module with signature:
        #   raw_dps2(model, latents_pos, inverseop, measurement, zeta, num_steps)
        
        if measurement is None:
            recon = dps_uncond(
                net=self.model,
                batch_size=1,
                resolution=self.image_size,
                psize=psize,
                pad=pad,
                num_steps=num_steps,
                sigma_min=0.003,
                sigma_max=10.0,
                rho=7,
                device=self.device,
                randn_like=torch.randn_like,
            )
            
            # print(f"recon shape: {recon.shape}")
            recon_cpu = recon.cpu()
            mag = torch.abs(recon_cpu.squeeze(0).squeeze(0)).numpy()
            # print(f"recon shape: {mag.shape}")
            mag_clip = np.clip(mag, 0, 1)
            return mag_clip, 0, 0, 0, 0, 0, 0
        
        else:    
            recon, a, b, c, d, e, f = dps2(
                                        net=self.model,
                                        latents=self.latents,
                                        latents_pos=self.latents_pos,
                                        inverseop=inverse_op,
                                        measurement=measurement,
                                        clean=clean,
                                        pad=pad,
                                        psize=psize,
                                        zeta=zeta,
                                        num_steps=num_steps,
                                        save_dir=save_dir,
                                        tag=tag
                                    )
            return recon, a, b, c, d, e, f
    
    def _evaluate_zeta(self, zeta, num_steps, subset):
        scores = []
        for idx in subset:
            meas, gt, invop = self._load_sample(idx)
            _, _, recon_psnr, _, _, _, _ = self.dps2_wrapper(invop, meas, gt, zeta, self.pad, self.psize, num_steps)
            scores.append(recon_psnr)
        return np.mean(scores)
    

    def sweep_patch_sizes(
        self,
        num_trials: int,
        patch_sizes: list[int],
        zeta: float,
        num_steps: int,
        save_dir: str,
        algo: str,
        gpus: list[int] = None,
        tag: str = "",
        report_every: int = 10,
    ):
        """
        For each patch size in patch_sizes, run DPS on num_trials random samples,
        save their figures, record per-sample metrics + overall mean±std in CSV.
        """
        os.makedirs(save_dir, exist_ok=True)
        # pick random subset once
        subset = random.sample(self.val_indices, num_trials)

        # prepare CSV
        csv_path = os.path.join(save_dir, "patch_sweep_metrics.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "psize", "idx", "psnr", "ssim", "nrmse"
            ])
            writer.writeheader()

            summary = {}
            for psize in patch_sizes:
                # reset per-psize list
                summary[psize] = {"psnr":[], "ssim":[], "nrmse":[]}
                run_dir = os.path.join(save_dir, f"psize_{psize}/")
                os.makedirs(run_dir, exist_ok=True)

                # update self.psize & pad for this run
                self.psize = psize
                self._build_latents_and_pos(pad_override=psize)

                for i, idx in enumerate(subset, start=1):
                    meas, gt, invop = self._load_sample(idx)
                    args = dict(
                        inverse_op=invop,
                        measurement=meas.cuda(),
                        clean=gt.cuda(),
                        zeta=zeta,
                        pad=psize,
                        psize=psize,
                        num_steps=num_steps,
                        save_dir=run_dir,
                        tag=f"{tag}_psize{psize}_{idx}"
                    )
                    if algo.lower() == "padis":
                        recon, _, psnr_val, _, ssim_val, _, nrmse_val = self.dps2_wrapper(**args)
                    else:
                        args.pop("pad"); args.pop("psize")
                        recon, _, psnr_val, _, ssim_val, _, nrmse_val = self.dps_edm_wrapper(**args)

                    # record
                    writer.writerow({
                        "psize": psize,
                        "idx": idx,
                        "psnr": psnr_val,
                        "ssim": ssim_val,
                        "nrmse": nrmse_val,
                    })
                    summary[psize]["psnr"].append(psnr_val)
                    summary[psize]["ssim"].append(ssim_val)
                    summary[psize]["nrmse"].append(nrmse_val)

                    if i % report_every == 0:
                        m = sum(summary[psize]["psnr"])/len(summary[psize]["psnr"])
                        print(f"[psize={psize}] done {i}/{num_trials} — PSNR mean so far: {m:.2f}")

            # append summary rows
            writer.writerow({})
            writer.writerow({"psize": "MEAN±STD"})
            for psize, vals in summary.items():
                import numpy as np
                writer.writerow({
                    "psize": psize,
                    "psnr":  f"{np.mean(vals['psnr']):.2f}±{np.std(vals['psnr']):.2f}",
                    "ssim":  f"{np.mean(vals['ssim']):.4f}±{np.std(vals['ssim']):.4f}",
                    "nrmse": f"{np.mean(vals['nrmse']):.4f}±{np.std(vals['nrmse']):.4f}",
                })

        print(f"Patch‐sweep complete; metrics in {csv_path}")


    def sweep_masks(
        self,
        num_trials: int,
        mask_list: list[int],
        zeta: float,
        num_steps: int,
        save_dir: str,
        algo: str,
        gpus: list[int] = None,
        tag: str = "",
        report_every: int = 10,
    ):
        """
        For each mask in mask_list, run DPS on num_trials random samples,
        save figures, record per-sample metrics + overall mean±std in CSV.
        """
        os.makedirs(save_dir, exist_ok=True)
        subset = random.sample(self.val_indices, num_trials)

        csv_path = os.path.join(save_dir, "mask_sweep_metrics.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "mask", "idx", "psnr", "ssim", "nrmse"
            ])
            writer.writeheader()

            summary = {}
            for mask in mask_list:
                summary[mask] = {"psnr":[], "ssim":[], "nrmse":[]}
                run_dir = os.path.join(save_dir, f"mask_{mask}")
                os.makedirs(run_dir, exist_ok=True)

                # update self.mask_select
                self.mask_select = mask

                for i, idx in enumerate(subset, start=1):
                    meas, gt, invop = self._load_sample(idx, seed_ind=mask)
                    args = dict(
                        inverse_op=invop,
                        measurement=meas.cuda(),
                        clean=gt.cuda(),
                        zeta=zeta,
                        pad=self.pad,
                        psize=self.psize,
                        num_steps=num_steps,
                        save_dir=run_dir,
                        tag=f"{tag}_mask{mask}_{idx}"
                    )
                    if algo.lower() == "padis":
                        recon, _, psnr_val, _, ssim_val, _, nrmse_val = self.dps2_wrapper(**args)
                    else:
                        args.pop("pad"); args.pop("psize")
                        recon, _, psnr_val, _, ssim_val, _, nrmse_val = self.dps_edm_wrapper(**args)

                    writer.writerow({
                        "mask": mask,
                        "idx": idx,
                        "psnr": psnr_val,
                        "ssim": ssim_val,
                        "nrmse": nrmse_val,
                    })
                    summary[mask]["psnr"].append(psnr_val)
                    summary[mask]["ssim"].append(ssim_val)
                    summary[mask]["nrmse"].append(nrmse_val)

                    if i % report_every == 0:
                        m = sum(summary[mask]["psnr"])/len(summary[mask]["psnr"])
                        print(f"[mask={mask}] done {i}/{num_trials} — PSNR mean so far: {m:.2f}")

            writer.writerow({})
            writer.writerow({"mask": "MEAN±STD"})
            for mask, vals in summary.items():
                import numpy as np
                writer.writerow({
                    "mask": mask,
                    "psnr":  f"{np.mean(vals['psnr']):.2f}±{np.std(vals['psnr']):.2f}",
                    "ssim":  f"{np.mean(vals['ssim']):.4f}±{np.std(vals['ssim']):.4f}",
                    "nrmse": f"{np.mean(vals['nrmse']):.4f}±{np.std(vals['nrmse']):.4f}",
                })

        print(f"Mask‐sweep complete; metrics in {csv_path}")

    
    def hyperparam_search(
        self,
        zeta_min: float = 1.0,
        zeta_max: float = 10.0,
        grid_points: int = 5,
        random_samples: int = 5,
        default_steps: int = 100,
        subset_size: int = 3,
    ):
        """
        1) coarse grid of ζ in [zeta_min,zeta_max]
        2) random refine ±50% around best grid ζ
        Returns best ζ.
        """
        subset = self.val_indices[:subset_size]

        grid_zetas = np.linspace(zeta_min, zeta_max, grid_points)
        best_z, best_score = None, -np.inf
        for z in grid_zetas:
            avg_psnr = self._evaluate_zeta(z, default_steps, subset)
            if avg_psnr > best_score:
                best_z, best_score = z, avg_psnr

        # Phase 2: random refine around best_z
        low, high = max(zeta_min, best_z*0.5), min(zeta_max, best_z*1.5)
        rand_zetas = np.random.uniform(low, high, random_samples)
        for z in rand_zetas:
            avg_psnr = self._evaluate_zeta(z, default_steps, subset)
            if avg_psnr > best_score:
                best_z, best_score = z, avg_psnr

        return best_z
    
    def evaluate_uncertainty(
        self,
        mask_list: list[int],
        zeta: float,
        num_steps: int,
        pad: int,
        psize: int,
        algo: str,
        save_dir: str = None,
        gpus: list[int] = None,
        report_every: int = 1,
        tag: str = None,
    ):
        """
        For each val sample, run DPS over all masks in mask_list,
        save the N reconstructions + pixel‐wise mean & std maps.
        Works across multiple GPUs just like evaluate().
        """
        os.makedirs(save_dir, exist_ok=True)
        uncer_dir = os.path.join(save_dir, "uncertainty")
        os.makedirs(uncer_dir, exist_ok=True)

        # pre‐create per‐sample folders
        for idx in self.val_indices:
            os.makedirs(os.path.join(uncer_dir, str(idx)), exist_ok=True)

        if gpus is None:
            gpus = [torch.cuda.current_device()]

        # split samples across GPUs
        splits = [self.val_indices[i::len(gpus)] for i in range(len(gpus))]

        def worker(subset, gpu_id):
            torch.cuda.set_device(gpu_id)
            self.model      = self.model.cuda(gpu_id)
            self.latents    = self.latents.to(gpu_id)
            self.latents_pos= self.latents_pos.to(gpu_id)

            for i, idx in enumerate(subset, start=1):
                recon_list = []
                for mask in mask_list:
                    # 1) load sample for this mask, move to GPU
                    meas, gt, invop = self._load_sample(idx, mask)
                    meas = meas.cuda(gpu_id)
                    gt   = gt.cuda(gpu_id)
                    invop.maps  = invop.maps.cuda(gpu_id)
                    invop.mask  = invop.mask.cuda(gpu_id)

                    tag_label = f"{idx}_mask{mask}"
                    # 2) run DPS
                    if algo.lower() == "padis":
                        recon, *_ = self.dps2_wrapper(
                            invop, meas, gt, zeta, pad, psize, num_steps,
                            save_dir=os.path.join(uncer_dir, str(idx)), tag=tag_label
                        )
                    else:
                        recon, *_ = self.dps_edm_wrapper(
                            invop, meas, gt, zeta, num_steps,
                            save_dir=os.path.join(uncer_dir, str(idx)), tag=tag_label
                        )

                    recon_np = recon.cpu().numpy()
                    recon_list.append((mask, recon_np))

                    # 3) save the raw recon
                    sample_dir = os.path.join(uncer_dir, str(idx))
                    np.save(
                        os.path.join(sample_dir, f"recon_mask{mask}.npy"),
                        recon_np
                    )

                # 4) once all masks done for this sample → compute mean & std maps
                stack = np.stack([r for _, r in recon_list], axis=0)
                mean_map = np.mean(stack, axis=0)
                std_map  = np.std(stack, axis=0)

                np.save(os.path.join(sample_dir, "mean_map.npy"), mean_map)
                np.save(os.path.join(sample_dir,  "std_map.npy"), std_map)

                # optional progress report
                if i % report_every == 0 or i == len(subset):
                    print(f"[GPU{gpu_id}] done {i}/{len(subset)} samples")

        # launch threads
        threads = []
        for gpu, subset in zip(gpus, splits):
            t = threading.Thread(target=worker, args=(subset, gpu))
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
        
        print("Done with the uncertainty map generation.")


    def evaluate(
        self,
        zeta: float,
        num_steps: int,
        pad: int,
        psize: int,
        algo: str,
        save_dir: str,
        tag: str,
        gpus: list[int] = None,
        report_every: int = 10,
    ):
        """
        Runs DPS2 on all 100 validation volumes, saves side-by-side figures,
        and returns metrics dict with avg+std of PSNR, SSIM, NRMSE.
        """
        os.makedirs(save_dir, exist_ok=True)
        recons_dir = os.path.join(save_dir, "recons")
        os.makedirs(recons_dir, exist_ok=True)
        
        if gpus is None:
            gpus = [torch.cuda.current_device()]
        
        splits = [self.val_indices[i::len(gpus)] for i in range(len(gpus))]
        results = {gpu: {'idx':[], 'psnr':[], 'ssim':[], 'nrmse':[]} for gpu in gpus}
                
        def worker(subset, gpu_id):
            torch.cuda.set_device(gpu_id)
            self.model = self.model.cuda(gpu_id)
            self.latents = self.latents.to(gpu_id)
            self.latents_pos= self.latents_pos.to(gpu_id)
            local = results[gpu_id]
            for i, idx in enumerate(subset, start=1):
                tag_label = f"{idx}_{tag}"
                meas, gt, invop = self._load_sample(idx)
                meas = meas.cuda(gpu_id)
                gt   = gt.cuda(gpu_id)
                invop.maps = invop.maps.cuda(gpu_id)
                invop.mask = invop.mask.cuda(gpu_id)
                
                if algo == "padis":
                    recon, _, recon_psnr, _, recon_ssim, _, recon_nrmse = self.dps2_wrapper(
                        invop, meas, gt, zeta, pad, psize, num_steps, save_dir, tag_label
                    )
                else:
                    recon, _, recon_psnr, _, recon_ssim, _, recon_nrmse = self.dps_edm_wrapper(
                        invop, meas, gt, zeta, num_steps, save_dir, tag_label
                    )
                    
                # save
                np.save(os.path.join(recons_dir, f"recon_{tag}_{idx}.npy"),
                        recon.cpu().numpy())

                local['idx'].append(int(idx))
                local['psnr'].append(recon_psnr)
                local['ssim'].append(recon_ssim)
                local['nrmse'].append(recon_nrmse)

                # running report
                if i % report_every == 0 or i == len(subset):
                    m = np.mean(local['psnr'])
                    s = np.std(local['psnr'])
                    print(f"[GPU{gpu_id}] {i}/{len(subset)} — PSNR {m:.2f}±{s:.2f}")
        
        threads = []
        for gpu, subset in zip(gpus, splits):
            t = threading.Thread(target=worker, args=(subset, gpu))
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
        
        all_idx  = sum((results[g]['idx']   for g in gpus), [])
        all_psnr = sum((results[g]['psnr'] for g in gpus), [])
        all_ssim = sum((results[g]['ssim'] for g in gpus), [])
        all_nrm  = sum((results[g]['nrmse'] for g in gpus), [])
        
        per_image = {
            idx: {'psnr': psnr, 'ssim': ssim, 'nrmse': nrm}
            for idx, psnr, ssim, nrm in zip(all_idx, all_psnr, all_ssim, all_nrm)
        }

        summary = {
            'psnr_mean': np.mean(all_psnr),  'psnr_std': np.std(all_psnr),
            'ssim_mean': np.mean(all_ssim),  'ssim_std': np.std(all_ssim),
            'nrmse_mean': np.mean(all_nrm),   'nrmse_std': np.std(all_nrm),
        }  
        
        metrics = {
            'per_image': per_image,
            'summary': summary
        }
        
        with open(os.path.join(save_dir, 'metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=2)
        
        return metrics

    def load_model(self, model_path: str, device: str = 'cuda'):
        """Load the EMA network from a .pkl snapshot."""
        with dnnlib.util.open_url(model_path, verbose=False) as f:
            model = pickle.load(f)['ema']
        return model.to(device).eval()
    
    def generate_unconditional_samples(
        self,
        model_paths: list[str],
        output_root: str,
        num_samples_per_model: int = 5,
        algo: str = "padis",
        device: str = 'cuda',
    ):
        """
        For each path in model_paths:
        - load the EMA model
        - create a subfolder under output_root using the model's filename
        - generate num_samples_per_model unconditional images (with distinct seeds)
        - save each as sample_XX_seedYYYY.png
        """
        os.makedirs(output_root, exist_ok=True)
        base_seed = int(time.time())  # changing each run

        for m_idx, model_path in enumerate(model_paths):
            model_name = Path(model_path).parent.name
            out_dir = os.path.join(output_root, model_name)
            os.makedirs(out_dir, exist_ok=True)

            print(f"[{m_idx+1}/{len(model_paths)}] Loading model {model_name}...")
            model = self.load_model(model_path, device)
            self.model = model
            self.latents = self._build_latents_and_pos()

            for i in range(num_samples_per_model):
                seed = base_seed + m_idx * num_samples_per_model + i
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)

                # -- sample and save --
                if algo == "padis":
                    recon, *_ = self.dps2_wrapper(
                        inverse_op=None,
                        measurement=None,
                        clean=None,
                        zeta=0.0,  # not used
                        pad=self.pad,
                        psize=self.psize,
                        num_steps=65,
                        save_dir=out_dir,
                        tag=f"uncond_{i:02d}"
                    )
                else:
                    recon, *_ = self.dps_edm_wrapper(
                        inverse_op=None,
                        measurement=None,
                        clean=None,
                        zeta=0.0,  # not used
                        num_steps=130,
                        save_dir=out_dir,
                        tag=f"uncond_{i:02d}"
                    )
                    
                np.save(os.path.join(out_dir, f"sample_{i:02d}_seed{seed}.npy"), recon)
                
                plt.figure(figsize=(4,4), dpi=100)
                plt.imshow(recon, cmap='gray')
                plt.axis('off')
                plt.tight_layout(pad=0)

                save_path = os.path.join(out_dir, f"sample_{i:02d}_seed{seed}.png")
                plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
                plt.close()
            
            print(f"  ✔ Saved {num_samples_per_model} samples → {out_dir}")
    
    


def parse_args():
    parser = argparse.ArgumentParser(description="DPS Hyperparameter Evaluation")
    parser.add_argument("--model_path", type=str, required=True, help="Path to network-snapshot .pkl")
    parser.add_argument("--val_dir", type=str, required=True, help="Validation directory with .pt samples")
    parser.add_argument("--image_size", type=int, default=384, help="Ground truth image size")
    parser.add_argument("--pad", type=int, default=64, help="Padding for DPS2")
    parser.add_argument("--psize", type=int, default=64, help="Patch size for DPS2")
    parser.add_argument("--save_dir", type=str, required=True, help="Directory to save reconstructions")
    parser.add_argument("--mask_select", type=int, default=7, help="Mask index to use")
    parser.add_argument("--val_count", type=int, default=2, help="Number of volumes to use")
    parser.add_argument("--seed", type=int, default=123, help="Random seed")
    parser.add_argument("--zeta", type=float, help="Chosen zeta value")
    parser.add_argument("--steps", type=int, required=True, help="Number of DPS steps")
    parser.add_argument("--gpus", type=int, nargs="+", default=None, help="List of GPU ids")
    parser.add_argument("--report_every", type=int, default=1, help="Report interval")
    parser.add_argument("--algo", type=str, required=True, help="padis or edm")
    return parser.parse_args()      
        

# model_path = "/home/rohan/PaDIS/training-runs/00081-aapm_3-uncond-ddpmpp-pedm-gpus1-batch4-fp32/network-snapshot-001461.pkl"
# # model_path = "/home/rohan/PaDIS/training-runs/00082-aapm_3-uncond-ddpmpp-pedm-gpus1-batch4-fp32/network-snapshot-001451.pkl"
# val_dir = "/data/datasets/fastmri/brain_val/32dB"
# image_size=384
# pad, psize = 64, 64
# save_dir = "/home/rohan/mri/mri_test_run/"

def main():  
    args = parse_args()
    
    print(f'Loading network from "{args.model_path}"...')
    with dnnlib.util.open_url(args.model_path, verbose=False) as f:
        model = pickle.load(f)['ema'].cuda()
    
    opt = DPSHyperEvaluator(
        model,
        mask_select=args.mask_select,
        val_dir=args.val_dir,
        image_size=args.image_size,
        pad=args.pad, psize=args.psize,
        val_count=args.val_count,
        seed=args.seed
    )
    
    best_zeta = args.zeta
    best_steps = args.steps
    print(f"Chosen ζ={best_zeta:.2f}, steps={best_steps}")
    
    # opt.sweep_patch_sizes(
    #     num_trials=args.val_count,
    #     patch_sizes=[96],
    #     zeta=args.zeta,
    #     num_steps=args.steps,
    #     save_dir=os.path.join(args.save_dir, "patch_sweep"),
    #     algo=args.algo,
    #     gpus=args.gpus,
    #     tag="patch_sweep",
    #     report_every=args.report_every,
    # )
    
    # opt.evaluate_uncertainty(
    #     mask_list=[0,1,2,3,4,5,6,7,8,9],  # whatever masks you want
    #     zeta=args.zeta,
    #     num_steps=args.steps,
    #     pad=args.pad,
    #     psize=args.psize,
    #     algo=args.algo,
    #     save_dir=os.path.join(args.save_dir, "uncertainty_run"),
    #     gpus=args.gpus,
    #     report_every=args.report_every
    # )
    
    # best_zeta = opt.hyperparam_search()
    
    # metrics = opt.evaluate(best_zeta, 
    #                        best_steps, 
    #                        args.pad, args.psize, 
    #                        save_dir=args.save_dir, 
    #                        tag="patch",
    #                        gpus=args.gpus,
    #                        algo=args.algo,
    #                        report_every=args.report_every,
    #                     )
    
    # psnr_mean, psnr_std   = metrics['summary']['psnr_mean'],   metrics['summary']['psnr_std']
    # ssim_mean, ssim_std   = metrics['summary']['ssim_mean'],   metrics['summary']['ssim_std']
    # nrmse_mean, nrmse_std = metrics['summary']['nrmse_mean'], metrics['summary']['nrmse_std']
    
    # print(f"PSNR:  {psnr_mean:.2f} ± {psnr_std:.2f}")
    # print(f"SSIM:  {ssim_mean:.4f} ± {ssim_std:.4f}")
    # print(f"NRMSE: {nrmse_mean:.4f} ± {nrmse_std:.4f}")
    
    # opt.generate_unconditional_samples(
    #     model_paths=[
    #         # "/home/rohan/PaDIS/training-runs/00082-aapm_3-uncond-ddpmpp-pedm-gpus1-batch4-fp32/network-snapshot-001451.pkl", 
    #         # "/home/rohan/PaDIS/training-runs/00081-aapm_3-uncond-ddpmpp-pedm-gpus1-batch4-fp32/network-snapshot-001461.pkl",
    #         "/home/rohan/PaDIS/training-runs/00087-aapm_3-uncond-ddpmpp-pedm-gpus1-batch4-fp32/network-snapshot-001451.pkl",
    #         "/home/rohan/PaDIS/training-runs/00059-aapm_3-uncond-ddpmpp-pedm-gpus2-batch4-fp32/network-snapshot-001461.pkl",
    #         "/home/rohan/checkpoints/padis25_network-snapshot-001451.pkl"],
    #     output_root=args.save_dir,
    #     num_samples_per_model=3,
    #     algo=args.algo,
    #     device='cuda'
    # )
    
    opt.generate_unconditional_samples(
        model_paths=[
            # "/home/rohan/PaDIS/training-runs/00082-aapm_3-uncond-ddpmpp-pedm-gpus1-batch4-fp32/network-snapshot-001451.pkl", 
            # "/home/rohan/PaDIS/training-runs/00081-aapm_3-uncond-ddpmpp-pedm-gpus1-batch4-fp32/network-snapshot-001461.pkl",
            "/home/rohan/EDM-FastMRI/models/edm/brain/32dB/00007--uncond-ddpmpp-edm-gpus1-batch4-fp32-container_test/network-snapshot-000650.pkl",
            "/home/rohan/EDM-FastMRI/models/edm/brain/32dB/00010--uncond-ddpmpp-edm-gpus1-batch8-fp32-container_test/network-snapshot-000650.pkl",
            "/home/rohan/EDM-FastMRI/models/edm/brain/32dB/00011--uncond-ddpmpp-edm-gpus1-batch8-fp32-container_test/network-snapshot-000650.pkl",
            "/home/rohan/EDM-FastMRI/models/edm/brain/32dB/00012--uncond-ddpmpp-edm-gpus1-batch8-fp32-container_test/network-snapshot-000650.pkl",
            "/home/rohan/EDM-FastMRI/models/edm/brain/32dB/00013--uncond-ddpmpp-edm-gpus1-batch8-fp32-container_test/network-snapshot-000650.pkl",
            ],
        output_root=args.save_dir,
        num_samples_per_model=3,
        algo=args.algo,
        device='cuda'
    )
    

if __name__ == "__main__":
    main()
    
    