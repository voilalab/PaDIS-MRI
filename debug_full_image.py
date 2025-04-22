import os
import re
import click
import tqdm
import pickle
import numpy as np
import torch
import PIL.Image
import dnnlib
from training.pos_embedding import Pos_Embedding
import scipy.io
from diffusers import AutoencoderKL
import random
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
import sys
from inverse_operators import *
from denoise_padding import denoisedFromPatches, getIndices, denoisedOverlap, denoisedTile

torch.manual_seed(123)
np.random.seed(123)


def fftmod(x):
    x[...,::2,:] *= -1
    x[...,:,::2] *= -1
    return x

def makeFigures(noisy2, denoised2, orig2, i, imsize=256):
    # out_dir = '/home/rohan/ct_data/results_ct_rerun_jan22/'
    out_dir = '/home/rohan/mri/dps_debug_whole/'
    # Process each input tensor.
    noisy_mag = torch.abs(noisy2.squeeze(0))
    denoised_mag = torch.abs(denoised2.squeeze(0))
    orig_mag = torch.abs(orig2.squeeze(0))
    
    plt.imshow(denoised_mag.cpu().numpy())
    plt.savefig(f"{out_dir}_temp.png")

    # Convert to NumPy arrays.
    noisy_np = noisy_mag.cpu().numpy()
    denoised_np = denoised_mag.cpu().numpy()
    orig_np = orig_mag.cpu().numpy()

    # Clip images for visualization.
    noisy_np = np.clip(noisy_np, 0, 1)
    denoised_np = np.clip(denoised_np, 0, 1)
    orig_np = np.clip(orig_np, 0, 1)

    # Compute PSNR values.
    noisypsnr = psnr(noisy_np, orig_np, data_range=1)
    denoisedpsnr = psnr(denoised_np, orig_np, data_range=1)

    # Plot the images.
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 3, 1)
    plt.imshow(noisy_np, cmap='gray')
    plt.axis('off')
    plt.title(f"FBP Recon\nPSNR: {noisypsnr:.2f}")

    plt.subplot(1, 3, 2)
    plt.imshow(denoised_np, cmap='gray')
    plt.axis('off')
    plt.title(f"Diffusion Recon\nPSNR: {denoisedpsnr:.2f}")

    plt.subplot(1, 3, 3)
    plt.imshow(orig_np, cmap='gray')
    plt.axis('off')
    plt.title("Ground Truth")

    plt.savefig(f"{out_dir}{i}_021_fastmriedm2.png")
    plt.show()
    plt.close('all')

def plotter(img, name):
    """
    Plot and save a complex image.
    Handles various input shapes and ensures proper conversion.
    """
    outdir = '/home/rohan/ct_data/results_ct_rerun_jan22/'
    
    # Handle different input shapes and make sure we get to a 2D array
    if torch.is_complex(img):
        # For complex tensors, take the magnitude
        img = torch.abs(img)
    
    # Convert to numpy and squeeze extra dimensions
    img_np = img.detach().cpu().numpy()
    
    # Keep squeezing until we have a 2D array or hit the minimum dimensions
    while img_np.ndim > 2:
        img_np = np.squeeze(img_np, axis=0)
    
    # If we still have a 3D array (unlikely but possible), take the first channel
    if img_np.ndim == 3:
        img_np = img_np[0]  # Take first channel
    
    # Ensure we have a 2D array now
    if img_np.ndim != 2:
        raise ValueError(f"Failed to convert tensor to 2D array. Current shape: {img_np.shape}")
    
    plt.figure(figsize=(8, 8))
    plt.imshow(img_np, cmap='gray')
    plt.colorbar()
    plt.title(name)
    plt.savefig(f"{outdir}_{name}.png")
    plt.close()



def pinv(net, latents, latents_pos, inverseop, noisy=None, randn_like = torch.randn_like, num_steps=18,
              clean=None, sigma_min=0.005, sigma_max = 0.05, rho=7, zeta=0.3, pad=64, psize=64,
              S_churn=0, S_min=0, S_max=float('inf'), S_noise=1,):
    w = len(latents[0,0,0,:])
    fbp = torch.clamp(inverseop.Adagger(noisy), min=0, max=1)
    return torch.nn.functional.pad(fbp, (pad, pad, pad, pad), "constant", 0)

def measurement_cond_fn(ksp_measured, x_prev, x0hat, inverseop, pad=96, w=256):
    """
    Enforces measurement consistency by converting the denoised image (x0hat)
    to a two-channel real representation (if necessary), cropping to the unpadded region,
    and then applying the forward operator.
    """
    if torch.is_complex(x0hat):
        x0hat_ri = torch.view_as_real(x0hat).squeeze(1).permute(0, 3, 1, 2)
    else:
        x0hat_ri = x0hat

    cropped_x0hat = x0hat_ri if pad == 0 else x0hat_ri[:, :, pad:pad+w, pad:pad+w]
    
    pred_kspace = inverseop.forward(cropped_x0hat)
    # print(f"ksp shape: {ksp_measured.shape}, pred_kspace: {pred_kspace.shape}, type1={ksp_measured.dtype}, type2={pred_kspace.dtype}")
    difference = ksp_measured - pred_kspace
    norm = torch.linalg.norm(difference)
    norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]
    return norm_grad

# def dps_whole_image(
#     net,
#     measurement,
#     clean,
#     inverseop,
#     batch_size=1,
#     resolution=384,
#     num_steps=96,
#     sigma_min=0.004,
#     sigma_max=10,
#     rho=7,
#     l_ss=3.0,  # likelihood step size (same as zeta in your original code)
#     inner_steps=10,  # Number of inner loop iterations
#     device='cuda',
#     randn_like=torch.randn_like,
#     verbose=True,
#     class_labels=None,
# ):
    
#     was_training = net.training
#     net.eval()
    
#     x_init = inverseop.adjoint(measurement).detach()
    
#     step_indices = torch.arange(num_steps, dtype=torch.float64, device=device)
#     t_steps = (
#         sigma_max ** (1 / rho)
#         + (step_indices / (num_steps - 1)) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
#     ) ** rho
    
#     def s_fn(sigma): return 1 / torch.sqrt(1 + sigma ** 2)
#     def s_deriv_fn(sigma): return -sigma / (1 + sigma ** 2) ** 1.5
    
#     t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])
    
#     x = x_init.clone()
    
#     # Main sampling loop
#     for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
#         t_cur = t_cur.float()
#         t_next = t_next.float()
#         sigma = t_cur**2
        
#         h = t_next - t_cur
        
#         for j in range(inner_steps):
#             x = x.detach().requires_grad_(True)
            
#             if torch.is_complex(x):
#                 x_real = torch.view_as_real(x.squeeze(1)).permute(0, 3, 1, 2)
#             else:
#                 x_real = x
            
#             dplot(torch.complex(x_real[:, 0], x_real[:, 1]), f"{i}_{j}_a_x_model_in_iter")
#             denoised = net(x_real, sigma)
            
            
#             dplot(torch.complex(denoised[:, 0], denoised[:, 1]), f"{i}_{j}_b_D_model_out_iter")

#             if torch.is_complex(x):
#                 denoised_cplx = torch.complex(denoised[:, 0], denoised[:, 1]).unsqueeze(1)
#             else:
#                 denoised_cplx = denoised
                
#             score = (x - denoised_cplx) / sigma
          
#             d_prior = score
            
#             E_x_start = denoised  # This is the denoised estimate
            
#             Ax = inverseop.forward(E_x_start) # dim of 16 problem
            
#             residual = measurement - Ax
            
#             residual_flat = residual.reshape(x.shape[0], -1)
#             sse_ind = torch.norm(residual_flat, dim=-1)**2
#             sse = torch.sum(sse_ind)
            
            
#             likelihood_score = torch.autograd.grad(outputs=sse, inputs=x)[0]
            
#             if j < inner_steps - 1:
#                 x = x - (l_ss / torch.sqrt(sse_ind)[:,None,None,None]) * likelihood_score
#             else:
#                 x_next = x + h * d_prior - (l_ss / torch.sqrt(sse_ind)[:,None,None,None]) * likelihood_score
#                 x = x_next
            
#             dplot(x, f"{i}_{j}_c_completed_x_for")
#             if verbose and (j == inner_steps - 1 or j % 5 == 0):
#                 print(f"Outer step: {i}, Inner step: {j}, Noise: {sigma:.3e}, SSE: {sse.item():.3e}")
        
#         if i % 2 == 0 or i == num_steps - 1:
#             makeFigures(x_init.squeeze(1), x.squeeze(1).detach(), clean.squeeze(1), i)
    
#     net.train(was_training)
#     return x


import math
import torch

def dps_whole_image(
    net,
    measurement,    # [B,1,H,W], complex
    clean,          # [B,1,H,W], complex
    inverseop,
    batch_size=1,
    resolution=384,
    num_steps=96,
    sigma_min=0.004,
    sigma_max=10,
    rho=7,
    l_ss=3.0,           # likelihood step size
    inner_steps=10,     # Number of inner‑loop iters
    device='cuda',
    randn_like=torch.randn_like,
    verbose=True,
    class_labels=None,
):
    was_training = net.training
    net.eval()

    # zero‑filled adjoint
    x_init = inverseop.adjoint(measurement).detach()  # complex, [B,1,H,W]
    x = x_init.clone()

    # build sigma schedule
    idx = torch.arange(num_steps, dtype=torch.float64, device=device)
    sigma_steps = (
        sigma_max ** (1/rho)
        + idx / (num_steps - 1) * (sigma_min ** (1/rho) - sigma_max ** (1/rho))
    ) ** rho
    sigma_steps = torch.cat([net.round_sigma(sigma_steps), torch.zeros(1, dtype=torch.float64, device=device)])

    # main loop over noise levels
    for i, (sigma_cur, sigma_next) in enumerate(zip(sigma_steps[:-1], sigma_steps[1:])):
        sigma_cur  = sigma_cur.float()
        sigma_next = sigma_next.float()

        # VE‐SDE step size
        alpha = 0.5 * sigma_cur**2
        h     = sigma_next**2 - sigma_cur**2  # optional for measurement update

        for j in range(inner_steps):
            x_cur = x.detach().requires_grad_(True)   # complex [B,1,H,W]

            x_real = torch.view_as_real(x_cur.squeeze(1)).permute(0,3,1,2)  # [B,2,H,W]

            # ─── VE‐style noise injection ───
            noise   = sigma_cur * randn_like(x_real)
            x_noisy = x_real + noise

            dplot(torch.complex(x_noisy[:,0], x_noisy[:,1]), f"{i}_{j}_a_x_model_in")
            denoised = net(x_noisy, sigma_cur, class_labels)  # model expects (x, sigma)
            dplot(torch.complex(denoised[:,0], denoised[:,1]), f"{i}_{j}_b_D_model_out")

            # back to complex
            denoised_cplx = torch.complex(denoised[:,0], denoised[:,1]).unsqueeze(1)

            score = (denoised_cplx - x_cur) / (sigma_cur**2)

            # measurement consistency in complex
            E_x_start = denoised  # still real‐channels
            Ax = inverseop.forward(E_x_start)     # complex [B,coils,H,W]
            resid = measurement - Ax              
            flat  = resid.reshape(resid.shape[0], -1)
            sse_ind = torch.norm(flat, dim=-1)**2
            sse     = torch.sum(sse_ind)
            grad_l  = torch.autograd.grad(outputs=sse, inputs=x_cur)[0]

            # update
            if j < inner_steps - 1:
                x = x_cur - (l_ss / torch.sqrt(sse_ind)[:,None,None,None]) * grad_l
            else:
                x = x_cur + (alpha/2)*score - (l_ss / torch.sqrt(sse_ind)[:,None,None,None]) * grad_l

            dplot(x, f"{i}_{j}_c_completed_x_for")
            if verbose and (j == inner_steps-1 or j % 5 == 0):
                print(f"Step {i}.{j}: σ_cur={sigma_cur:.3e}, SSE={sse:.3e}")

        if i % 2 == 0 or i == num_steps-1:
            makeFigures(
                x_init.squeeze(1),
                x.squeeze(1).detach(),
                clean.squeeze(1),
                i
            )

    net.train(was_training)
    return x.detach()


def dps_whole_image_simple(
    net,
    measurement,      # [B,1,H,W], complex
    clean,            # [B,1,H,W], complex (for logging)
    inverseop,        # has .forward(real→k‑space) and .adjoint(k‑space→image)
    num_steps=1100,
    sigma_min=0.004,
    sigma_max=10.0,
    rho=7,
    zeta=3.0,         # measurement‐step size
    device='cuda',
    randn_like=torch.randn_like,
    verbose=True,
):
    net.eval()
    x_init = inverseop.adjoint(measurement).to(device)        # complex [B,1,H,W]
    x = x_init.clone()
    idx   = torch.arange(num_steps, dtype=torch.float64, device=device)
    t_steps  = (sigma_max**(1/rho) +
             idx/(num_steps-1)*(sigma_min**(1/rho)-sigma_max**(1/rho))
            )**rho                              # [N]
    t_steps = torch.cat([t_steps, torch.zeros(1, dtype=torch.float64, device=device)])  # t_N=0

    # 3) main Euler‐Maruyama loop
    for i in range(num_steps):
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
        
        print(i)
        # if verbose: print(f"    After diffusion update, x L2 norm: {torch.linalg.norm(x).item():.4f}")
        
        if i % 10 == 0 or i == num_steps-1:
            makeFigures(
                x_init.squeeze(1),
                x.squeeze(1).detach(),
                clean.squeeze(1),
                i
            )
    
    return x.detach()




def dps_whole_image2(
    net,
    measurement,
    clean,
    inverseop,
    batch_size=1,
    resolution=384,
    num_steps=96,
    sigma_min=0.004,
    sigma_max=10,
    rho=7,
    zeta=3.0,  # Renamed from l_ss to zeta for consistency with patch-based approach
    inner_steps=10,  # Number of inner loop iterations
    device='cuda',
    randn_like=torch.randn_like,
    verbose=True,
    class_labels=None,
):
    """
    Diffusion Posterior Sampling for whole-image model, modified to use fixed step size
    for direct comparison with patch-based approach.
    """
    # Setup
    net.eval()
    
    x_init = inverseop.adjoint(measurement).detach()
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=device)
    t_steps = (
        sigma_max ** (1 / rho)
        + (step_indices / (num_steps - 1)) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
    ) ** rho
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])
    
    x = x_init.clone()
    
    # Store metrics for tracking progress
    psnr_values = []
    
    # Main sampling loop
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        # Convert to float for network processing
        t_cur = t_cur.float()
        t_next = t_next.float()
        
        # Current noise level (sigma)
        sigma = t_cur**2
        
        # Time step for Euler update
        h = t_next - t_cur
        
        # For calculating alpha similar to patch-based version
        alpha = 0.5 * t_cur ** 2
        
        # Adding inner loop - multiple iterations per noise level
        for j in range(inner_steps):
            # Start tracking gradients for this step
            x = x.detach().requires_grad_(True)
            
            # Convert to real representation for the network
            if torch.is_complex(x):
                x_real = torch.view_as_real(x.squeeze(1)).permute(0, 3, 1, 2)
            else:
                x_real = x
            
            # Get denoised prediction from network
            denoised = net(x_real, sigma)
            
            # Convert back to complex if necessary
            if torch.is_complex(x):
                denoised_cplx = torch.complex(denoised[:, 0], denoised[:, 1]).unsqueeze(1)
            else:
                denoised_cplx = denoised
                
            # Calculate score (gradient of log probability)
            score = (x - denoised_cplx) / sigma
            
            # Apply forward model to get predicted measurements
            Ax = inverseop.forward(denoised)
            
            # Calculate measurement residual
            residual = measurement - Ax
            
            # Calculate sum of squared errors (for logging only)
            residual_flat = residual.reshape(x.shape[0], -1)
            sse_ind = torch.norm(residual_flat, dim=-1)**2
            sse = torch.sum(sse_ind)
            
            # Calculate gradient of likelihood term
            likelihood_score = torch.autograd.grad(outputs=sse, inputs=x)[0]
            
            # Apply fixed step size update (non-adaptive) for data consistency
            x = x - zeta * likelihood_score
            
            if verbose and (j == inner_steps - 1 or j % 5 == 0):
                print(f"Outer step: {i}, Inner step: {j}, Noise: {sigma:.3e}, SSE: {sse.item():.3e}")
                print(f"zeta: {zeta}, ||likelihood_score||: {torch.norm(likelihood_score).item():.6f}")
        
        # Generate random noise for diffusion update
        z = randn_like(x)
        
        # Apply diffusion update using SDE discretization 
        # (matches patch-based approach rather than using Euler)
        if i < num_steps - 1:
            x = x + alpha/2 * score + torch.sqrt(alpha) * z
        else:
            x = x + alpha/2 * score
        
        # Calculate PSNR if ground truth is available
        if clean is not None:
            with torch.no_grad():
                current = x.squeeze(1)
                target = clean.squeeze(1)
                mse = torch.mean(torch.abs(current - target)**2)
                current_psnr = 10 * torch.log10(1.0 / mse)
                psnr_values.append(current_psnr.item())
                if verbose:
                    print(f"PSNR: {current_psnr:.2f} dB")
        
        # Visualization at regular intervals
        if i % 2 == 0 or i == num_steps - 1:
            makeFigures(x_init.squeeze(1), x.squeeze(1).detach(), clean.squeeze(1), i)
    
    # Print PSNR progression
    if len(psnr_values) > 0 and verbose:
        print("PSNR progression:", psnr_values)
    
    # Restore model state
    return x

def dplot(img, name):
    """
    Plot and save a complex image.
    Handles various input shapes and ensures proper conversion.
    """
    outdir = '/home/rohan/mri/dps_debug_whole/'
    
    # Handle different input shapes and make sure we get to a 2D array
    if torch.is_complex(img):
        # For complex tensors, take the magnitude
        img = torch.abs(img)
    
    # Convert to numpy and squeeze extra dimensions
    img_np = img.detach().cpu().numpy()
    img_np = np.clip(img_np, 0, 1)
    # Keep squeezing until we have a 2D array or hit the minimum dimensions
    while img_np.ndim > 2:
        img_np = np.squeeze(img_np, axis=0)
    
    # If we still have a 3D array (unlikely but possible), take the first channel
    if img_np.ndim == 3:
        img_np = img_np[0]  # Take first channel
    
    # Ensure we have a 2D array now
    if img_np.ndim != 2:
        raise ValueError(f"Failed to convert tensor to 2D array. Current shape: {img_np.shape}")
    
    plt.figure(figsize=(8, 8))
    plt.imshow(img_np, cmap='gray')
    plt.colorbar()
    plt.title(name)
    plt.savefig(f"{outdir}_{name}.png")
    plt.close()


#----------------------------------------------------------------------------
# Wrapper for torch.Generator that allows specifying a different random seed
# for each sample in a minibatch.

class StackedRandomGenerator:
    def __init__(self, device, seeds):
        super().__init__()
        self.generators = [torch.Generator(device).manual_seed(int(seed) % (1 << 32)) for seed in seeds]

    def randn(self, size, **kwargs):
        assert size[0] == len(self.generators)
        return torch.stack([torch.randn(size[1:], generator=gen, **kwargs) for gen in self.generators])

    def randn_like(self, input):
        return self.randn(input.shape, dtype=input.dtype, layout=input.layout, device=input.device)

    def randint(self, *args, size, **kwargs):
        assert size[0] == len(self.generators)
        return torch.stack([torch.randint(*args, size=size[1:], generator=gen, **kwargs) for gen in self.generators])

#----------------------------------------------------------------------------
# Parse a comma separated list of numbers or ranges and return a list of ints.
# Example: '1,2,5-10' returns [1, 2, 5, 6, 7, 8, 9, 10]

def parse_int_list(s):
    if isinstance(s, list): return s
    ranges = []
    range_re = re.compile(r'^(\d+)-(\d+)$')
    for p in s.split(','):
        m = range_re.match(p)
        if m:
            ranges.extend(range(int(m.group(1)), int(m.group(2))+1))
        else:
            ranges.append(int(p))
    return ranges

#----------------------------------------------------------------------------

def set_requires_grad(model, value):
    for param in model.parameters():
        param.requires_grad = value

#----------------------------------------------------------------------------

@click.command()
#directory based options
@click.option('--network', 'network_pkl',  help='Network pickle filename', metavar='PATH|URL',                      type=str, required=True)
@click.option('--outdir',                  help='Where to save the output images', metavar='DIR',                   type=str, required=True)
@click.option('--image_dir',                  help='Where to save the output images', metavar='DIR',                   type=str, required=True)
@click.option('--image_size',                help='Sample resolution', metavar='INT',                                 type=int, default=None)
@click.option('--pad',                help='Pad width', metavar='INT',                                 type=int, default=None)
@click.option('--psize',                help='Patch size', metavar='INT',                                 type=int, default=None)

#inverse operator options
@click.option('--views',                help='Number of CT views', metavar='INT',                                type=click.IntRange(min=1), default=20, show_default=True)
@click.option('--blursize',                help='Size of blur kernel', metavar='INT',                                type=click.IntRange(min=1), default=31, show_default=True)
@click.option('--channels',                help='Image channels', metavar='INT',                                type=click.IntRange(min=1), default=1, show_default=True)
@click.option('--name',                  help='Experiment type', metavar='ct_parbeam|ct_fanbeam|denoise',             type=click.Choice(['ct_parbeam', 'ct_fanbeam', 'lact', 'denoise', 'deblur_uniform', 'super']))
@click.option('--sigma',                help='Noise of measurement', metavar='FLOAT',                          type=click.FloatRange(min=0), default=0, show_default=True)
@click.option('--scale',                help='Superresolution scale', metavar='INT',                                type=click.IntRange(min=1), default=2, show_default=True)

@click.option('--class', 'class_idx',      help='Class label  [default: random]', metavar='INT',                    type=click.IntRange(min=0), default=None)

#solver options
@click.option('--steps', 'num_steps',      help='Number of sampling steps', metavar='INT',                          type=click.IntRange(min=1), default=18, show_default=True)
@click.option('--sigma_min',               help='Lowest noise level  [default: varies]', metavar='FLOAT',           type=click.FloatRange(min=0, min_open=True))
@click.option('--sigma_max',               help='Highest noise level  [default: varies]', metavar='FLOAT',          type=click.FloatRange(min=0, min_open=True))
@click.option('--rho',                     help='Time step exponent', metavar='FLOAT',                              type=click.FloatRange(min=0, min_open=True), default=7, show_default=True)
@click.option('--S_churn', 'S_churn',      help='Stochasticity strength', metavar='FLOAT',                          type=click.FloatRange(min=0), default=0, show_default=True)
@click.option('--S_min', 'S_min',          help='Stoch. min noise level', metavar='FLOAT',                          type=click.FloatRange(min=0), default=0, show_default=True)
@click.option('--S_max', 'S_max',          help='Stoch. max noise level', metavar='FLOAT',                          type=click.FloatRange(min=0), default='inf', show_default=True)
@click.option('--S_noise', 'S_noise',      help='Stoch. noise inflation', metavar='FLOAT',                          type=float, default=1, show_default=True)
@click.option('--zeta',                help='Step size', metavar='FLOAT',                          type=click.FloatRange(min=0), default=1.0, show_default=True)

@click.option('--solver',                  help='Ablate ODE solver', metavar='euler|heun',                          type=click.Choice(['euler', 'heun']))
@click.option('--disc', 'discretization',  help='Ablate time step discretization {t_i}', metavar='vp|ve|iddpm|edm', type=click.Choice(['vp', 've', 'iddpm', 'edm']))
@click.option('--schedule',                help='Ablate noise schedule sigma(t)', metavar='vp|ve|linear',           type=click.Choice(['vp', 've', 'linear']))
@click.option('--scaling',                 help='Ablate signal scaling s(t)', metavar='vp|none',                    type=click.Choice(['vp', 'none']))

def main(network_pkl, image_size, outdir, image_dir, name, views, blursize, scale,channels, sigma, pad, psize,
         device=torch.device('cuda'), **sampler_kwargs):
    # Load network.
    print(f'Loading network from "{network_pkl}"...')
    with dnnlib.util.open_url(network_pkl, verbose=False) as f:
        net = pickle.load(f)['ema'].to(device)
    net.eval()  
    
    num_files = 266
    filepath = "/data/datasets/fastmri/brain_val/32dB/"
    mask_select = 7
    
    # files = os.listdir(image_dir)
    # png_files = [file for file in files if file.endswith('.png')]
    inverseop = InverseOperator(image_size, name, views=views, channels=channels, blursize=blursize, scale_factor=scale)

    x_start = 0
    y_start = 0
    resolution = image_size + 2*pad
    x_pos = torch.arange(x_start, x_start+resolution).view(1, -1).repeat(resolution, 1)
    y_pos = torch.arange(y_start, y_start+resolution).view(-1, 1).repeat(1, resolution)
    x_pos = (x_pos / (resolution - 1) - 0.5) * 2.
    y_pos = (y_pos / (resolution - 1) - 0.5) * 2.
    latents_pos = torch.stack([x_pos, y_pos], dim=0).to(device)
    latents_pos = latents_pos.unsqueeze(0).repeat(1, 1, 1, 1)

    # allclean = np.zeros((len(png_files), image_size, image_size, channels))
    # allrecon = np.zeros((len(png_files), image_size, image_size, channels))
    print(f'Generating images to "{outdir}"...')
    totpsnr = 0
    totssim = 0
    psnrarr = []
    ssimarr = []
    
    for i in tqdm.tqdm(range(16, num_files)):
        print("\nValidation Sample " + str(i+1) + ":\n")
        data_file = filepath + f"sample_{i}.pt"
        cont = torch.load(data_file)
        
        gt_img = cont['gt'][None,None,...].cuda() #shape: [1, 1, 384, 384]
        dplot(gt_img, "gt_image_temp")
        s_maps = fftmod(cont['s_map'])[None,...].cuda()
        fs_ksp = fftmod(cont['ksp'])[None,...].cuda()
        mask_str = f"mask_{mask_select}"
        mask = cont[mask_str][None,...].cuda()
        ksp = mask * fs_ksp
        
        mri_inf_utils = MRI_utils(maps=s_maps, mask=mask)
        
        
        print("gt_img ", gt_img.shape)
        print("s_maps ", s_maps.shape)
        print("fs_ksp ", fs_ksp.shape)
        print("mask ", mask.shape)
        # print("adj_imag ", adj_img.shape) 
        
        latents = torch.randn([1, channels, image_size, image_size], device=device)
        sampler_kwargs = {key: value for key, value in sampler_kwargs.items() if value is not None}
        print(f"pad: {pad}, psize: {psize}")
        
        images = dps_whole_image_simple(net, ksp, gt_img, mri_inf_utils, device=device)
        # images = dps_uncond_edm(net, ksp, gt_img, mri_inf_utils, device=device)
        # images = dps_full(net, latents, latents_pos, mri_inf_utils, measurement=ksp, clean=gt_img, pad=pad, psize=64, **sampler_kwargs)
        # images = dps(net, latents, latents_pos, mri_inf_utils, clean=gt_img, measurement=ksp, pad=pad, psize=psize, **sampler_kwargs)
        # images = dps_improved(net, latents, latents_pos, mri_inf_utils, clean=gt_img, measurement=ksp, pad=pad, psize=psize, **sampler_kwargs)

#----------------------------------------------------------------------------

if __name__ == "__main__":
    main()

#----------------------------------------------------------------------------
