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
import torch.profiler
torch.manual_seed(123)
np.random.seed(123)

def clamp_complex_magnitude(x, min_mag=0.0, max_mag=1.0):
    """
    Clamps the magnitude of a complex tensor x into the range [min_mag, max_mag],
    preserving its phase (angle). 
    """
    # x.abs() gives the magnitude, shape = [B, ..., ...], real≥0
    mag = x.abs()
    # Safely compute the phase as x / (magnitude)
    # (Add a small epsilon so we don't divide by zero.)
    phase = x / (mag + 1e-8)
    # Clamp the magnitude
    mag_clamped = torch.clamp(mag, min_mag, max_mag)
    # Reconstruct the complex number with the new, clamped magnitude
    return mag_clamped * phase


def fftmod(x):
    x[...,::2,:] *= -1
    x[...,:,::2] *= -1
    return x


def _nrmse(pred: np.ndarray, true: np.ndarray) -> float:
    """
    Compute the normalized root-mean-square error between pred and true.
    """
    return np.linalg.norm(pred - true) / np.linalg.norm(true)

def makeFigures(noisy2, denoised2, orig2, i, out_dir='/home/rohan/ct_data/results_ct_rerun_jan22/', tag="022_patch", imsize=256, plot=True):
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
    
    noisyssim = ssim(noisy_np, orig_np, data_range=1)
    denoisedssim = ssim(denoised_np, orig_np, data_range=1)
    
    noisynrmse = _nrmse(noisy_np, orig_np)
    denoisednrmse = _nrmse(denoised_np, orig_np)

    if plot:
        # Plot the images.
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 3, 1)
        plt.imshow(noisy_np, cmap='gray')
        plt.axis('off')
        plt.title(f"Recon\nPSNR: {noisypsnr:.2f}")

        plt.subplot(1, 3, 2)
        plt.imshow(denoised_np, cmap='gray')
        plt.axis('off')
        plt.title(f"Diffusion Recon\nPSNR: {denoisedpsnr:.2f}")

        plt.subplot(1, 3, 3)
        plt.imshow(orig_np, cmap='gray')
        plt.axis('off')
        plt.title("Ground Truth")
        
        plt.savefig(f"{out_dir}{i}_{tag}.png")
        plt.show()
        plt.close('all')
    
    return noisypsnr, denoisedpsnr, noisyssim, denoisedssim, noisynrmse, denoisednrmse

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

def pc_sampling(net, latents, latents_pos, inverseop, noisy=None, randn_like = torch.randn_like, num_steps=18,
              clean=None, sigma_min=0.005, sigma_max = 0.05, rho=7, zeta=0.3, pad=64, psize=64,
              S_churn=0, S_min=0, S_max=float('inf'), S_noise=1,):
    w = len(latents[0,0,0,:])
    patches = w // psize + 1
    spaced = np.linspace(0, (patches-1)*psize, patches, dtype=int)
    x_init = torch.clamp(inverseop.Adagger(noisy), min=0, max=1)
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

    x_init = sigma_max*torch.randn(3, w, w).cuda()
    x = torch.nn.functional.pad(x_init, (pad, pad, pad, pad), "constant", 0)

    for i, (t_cur, t_next) in tqdm.tqdm(enumerate(zip(t_steps[:-1], t_steps[1:]))):
        if i == num_steps-1:
            break
        indices = getIndices(spaced, patches, pad, psize)
        D = denoisedFromPatches(net, torch.unsqueeze(x, 0), t_cur, latents_pos, None, indices, t_goal=0, wrong=False)
        D = torch.squeeze(D, dim=0)
        score = (D-x)/t_cur**2
        x = x + (t_cur**2 - t_next**2) * score
        z = randn_like(x)
        x = x + torch.sqrt(t_cur**2 - t_next**2) * z #predictor step

        Ainput = noisy-inverseop.A(x[:,pad:pad+w, pad:pad+w].to(dtype=torch.float32))
        stepsize = zeta/torch.norm(Ainput)
        x[:,pad:pad+w, pad:pad+w] += stepsize * inverseop.AT(Ainput)

        if i < num_steps-1:
            z = randn_like(x)
            D = denoisedFromPatches(net, torch.unsqueeze(x, 0), t_cur, latents_pos, None, indices, t_goal=0, wrong=False)
            D = torch.squeeze(D, dim=0)
            score = (D-x)/t_next**2
            r = 0.16
            eps = 2*r*torch.norm(z)/torch.norm(score)
            x = x + eps * score
            x = x + torch.sqrt(2*eps)*z #corrector step
            
            Ainput = noisy-inverseop.A(x[:,pad:pad+w, pad:pad+w].to(dtype=torch.float32))
            stepsize = zeta/torch.norm(Ainput)* min(40, t_cur*200)
            x[:,pad:pad+w, pad:pad+w] += stepsize * inverseop.AT(Ainput)

        if i%5 == 0 or i == num_steps-1:
            makeFigures(x_init, x[:,pad:pad+w, pad:pad+w].detach(), clean, i)
    return x

def adjoint_test(mri_utils, img_size=(384, 384)):
    """
    Test if the forward and adjoint operators of the MRI_utils class are truly adjoints
    of each other mathematically.
    
    Args:
        mri_utils: The MRI_utils object with forward and adjoint methods
        img_size: Size of the image (default: 384x384)
    
    Returns:
        Boolean indicating if the test passed
    """
    # Create a random complex image
    batch_size = 1
    x_real = torch.randn(batch_size, 2, *img_size, device='cuda')  # [1, 2, 384, 384] for real/imag channels
    
    # Apply forward to x to get k-space
    Ax = mri_utils.forward(x_real)
    print(f"Forward output shape: {Ax.shape}")
    
    # Create a random measurement in the same shape as the output of forward
    y = torch.randn_like(Ax)
    print(f"Random measurement shape: {y.shape}")
    
    # Apply adjoint to y
    ATy = mri_utils.adjoint(y)
    print(f"Adjoint output shape: {ATy.shape}, dtype: {ATy.dtype}")
    
    # Convert ATy to real/imag representation
    if ATy.dtype == torch.complex64 or ATy.dtype == torch.complex128:
        ATy_real = torch.view_as_real(ATy.squeeze(1)).permute(0, 3, 1, 2)  # [1, 2, 384, 384]
    else:
        ATy_real = ATy
    
    print(f"Converted adjoint output shape: {ATy_real.shape}")
    
    # Compute inner products for the adjoint test
    # For <Ax, y>, we need to match the complex data structure
    # First, ensure both are treated as complex
    Ax_flat = Ax.flatten()
    y_flat = y.flatten()
    ip1 = torch.sum(Ax_flat * torch.conj(y_flat)).real
    
    # For <x, A^T y>, similarly flatten and compute inner product
    x_flat = x_real.flatten()
    ATy_flat = ATy_real.flatten()
    ip2 = torch.sum(x_flat * torch.conj(ATy_flat)).real
    
    # Print results
    print(f"<Ax, y> = {ip1.item()}")
    print(f"<x, A^T y> = {ip2.item()}")
    relative_diff = torch.abs(ip1 - ip2) / (torch.abs(ip1) + 1e-10)
    print(f"Relative difference: {relative_diff.item()}")
    
    # They should be approximately equal (within numerical precision)
    return torch.isclose(ip1, ip2, rtol=1e-3)

def operator_sanity_check(mri_utils, gt_img):
    """
    Simple sanity check for MRI operators by doing forward->adjoint and measuring error.
    
    Args:
        mri_utils: The MRI_utils object
        gt_img: Ground truth image (complex tensor) [B, 1, H, W]
    
    Returns:
        RMSE between original and reconstructed images
    """
    print(f"Ground truth image shape: {gt_img.shape}, dtype: {gt_img.dtype}")
    
    # Convert ground truth to real/imag representation if needed
    if gt_img.dtype == torch.complex64 or gt_img.dtype == torch.complex128:
        gt_real = torch.view_as_real(gt_img.squeeze(1)).permute(0, 3, 1, 2)
    else:
        gt_real = gt_img
    
    print(f"Converted GT shape: {gt_real.shape}")
    
    # Apply forward operator to get k-space
    kspace = mri_utils.forward(gt_real)
    print(f"K-space shape: {kspace.shape}")
    
    # Apply adjoint to get image back
    recon_img = mri_utils.adjoint(kspace)
    print(f"Reconstructed image shape: {recon_img.shape}")
    
    # Calculate error
    if recon_img.shape != gt_img.shape:
        print("Warning: Shape mismatch between reconstruction and ground truth")
        if recon_img.dim() == 3 and gt_img.dim() == 4 and gt_img.shape[1] == 1:
            gt_img = gt_img.squeeze(1)
        elif recon_img.dim() == 4 and recon_img.shape[1] == 1 and gt_img.dim() == 3:
            recon_img = recon_img.squeeze(1)
    
    rmse = torch.norm(recon_img - gt_img) / torch.norm(gt_img)
    print(f"Forward-Adjoint Reconstruction RMSE: {rmse.item()}")
    
    # Visualize
    plotter(gt_img, "ground_truth")
    plotter(recon_img, "forward_adjoint_recon")
    
    return rmse.item()

def test_no_mask_operators(s_maps, gt_img):
    print("===== TESTING MRI OPERATORS WITHOUT MASKING =====")
    
    mri_utils = MRI_utils_no_mask(maps=s_maps)
    
    if gt_img.dtype == torch.complex64 or gt_img.dtype == torch.complex128:
        gt_real = torch.view_as_real(gt_img.squeeze(1)).permute(0, 3, 1, 2)
    else:
        gt_real = gt_img
    
    print(f"GT shape for operator test: {gt_real.shape}")
    
    kspace = mri_utils.forward(gt_real)
    print(f"K-space shape: {kspace.shape}")
    recon_img = mri_utils.adjoint(kspace)
    print(f"Reconstructed image shape: {recon_img.shape}")
    
    rmse = torch.norm(recon_img - gt_img) / torch.norm(gt_img)
    print(f"Forward-Adjoint Reconstruction RMSE without masking: {rmse.item()}")
    try:
        plotter(gt_img, "gt_no_mask")
        plotter(recon_img, "recon_no_mask")
    except Exception as e:
        print(f"Error plotting: {e}")
    
    print("\nRunning adjoint test without masking...")
    
    x_real = torch.randn(1, 2, gt_img.shape[-2], gt_img.shape[-1], device=gt_img.device)
    Ax = mri_utils.forward(x_real)
    y = torch.randn_like(Ax)
    ATy = mri_utils.adjoint(y)
    
    if ATy.dtype == torch.complex64 or ATy.dtype == torch.complex128:
        ATy_real = torch.view_as_real(ATy.squeeze(1)).permute(0, 3, 1, 2)  # [1, 2, 384, 384]
    else:
        ATy_real = ATy
    
    Ax_flat = Ax.flatten()
    y_flat = y.flatten()
    ip1 = torch.sum(Ax_flat * torch.conj(y_flat)).real
    
    x_flat = x_real.flatten()
    ATy_flat = ATy_real.flatten()
    ip2 = torch.sum(x_flat * torch.conj(ATy_flat)).real
    
    # Print results
    print(f"<Ax, y> = {ip1.item()}")
    print(f"<x, A^T y> = {ip2.item()}")
    relative_diff = torch.abs(ip1 - ip2) / (torch.abs(ip1) + 1e-10)
    print(f"Relative difference: {relative_diff.item()}")
    print(f"Adjoint test passed: {torch.isclose(ip1, ip2, rtol=1e-3)}")
    
    return rmse.item()

# def measurement_cond_fn(ksp_measured, x_prev, x0hat, inverseop, pad=24, w=256):
#     print(f"x0hat_input dim: {x0hat.shape}")
#     pred_kspace = inverseop.forward(x0hat)
#     print(f"pred_kspace dim: {pred_kspace.shape}")
#     difference = ksp_measured - pred_kspace
#     norm = torch.linalg.norm(difference)
#     norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]
#     # difference = measurement - inverseop.A(x0hat[:,pad:pad+w, pad:pad+w]).to(dtype=torch.float32)
#     # norm = torch.linalg.norm(difference)
#     # norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]
#     return norm_grad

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


def dps_uncond_edm(
    net,
    measurement,
    clean,
    inverseop,
    batch_size=1,
    resolution=384,
    num_steps=96,
    sigma_min=0.003,
    sigma_max=10,
    rho=7,
    zeta=6,
    device='cuda',
    randn_like=torch.randn_like,
):
    """
    Unconditional generation using a plain EDM model trained on full images (no patching).
    """
    was_training = net.training
    net.eval()

    # shape = (batch_size, net.img_channels, resolution, resolution)
    # x = sigma_max * randn_like(torch.empty(shape, device=device))

    x_init = inverseop.adjoint(measurement).detach()
    x = x_init.clone()
    
    # EDM noise schedule
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=device)
    t_steps = (
        sigma_max ** (1 / rho)
        + (step_indices / (num_steps - 1)) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
    ) ** rho
    t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])  # final step to 0

    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        print(f"Iter: {i}")
        t_cur = t_cur.float()
        t_next = t_next.float()
        sigma = t_cur**2
        alpha = 0.5*t_cur**2
        
        x = x.detach().requires_grad_(True)

        # Score estimation
        x_cplx = x
        x_real = torch.view_as_real(x_cplx).squeeze(1).permute(0, 3, 1, 2)
        denoised = net(x_real, sigma)  # EDM expects net(x, sigma)
        denoised_cplx = torch.complex(denoised[:, 0], denoised[:, 1]).unsqueeze(1)
        
        d_cplx = (x_cplx - denoised_cplx) / sigma  # score = (x - denoised) / sigma
        z = randn_like(x_cplx)
        
        x0hat = d_cplx
        norm_grad = measurement_cond_fn(
                        measurement, 
                        x_cplx,
                        x0hat,
                        inverseop,
                        pad=0,
                        w=resolution
                    )
        
        x_cplx = x_cplx - zeta * norm_grad
        
        x = x_cplx
        if i < num_steps - 1:
            x = x + alpha/2 * d_cplx + torch.sqrt(alpha) * z
        else:
            x = x + alpha/2 * d_cplx
            
        if i % 2 == 0 or i == num_steps - 1:
            cropped_x = torch.complex(x[:, 0], x[:, 1])
            print(f"cropped x: {cropped_x.shape}")
            cropped_x_init = x_init
            makeFigures(cropped_x_init.squeeze(1), cropped_x.squeeze(1).detach(), clean.squeeze(1), i)

    net.train(was_training)
    return x



def dps(net, latents, latents_pos, inverseop, measurement=None, randn_like=torch.randn_like, num_steps=18,
        clean=None, sigma_min=0.005, sigma_max=0.05, rho=7, zeta=0.3, pad=96, psize=64,
        S_churn=0, S_min=0, S_max=float('inf'), S_noise=1):
    """
    Diffusion-based reconstruction for MRI.
    
    The initial reconstruction (via the adjoint operator) is padded to the 
    trained resolution (using pad=96), and the diffusion model works on this padded image.
    In each iteration the denoising network is applied to the padded image without cropping,
    and measurement consistency is enforced by cropping only within the measurement_cond_fn.
    """
    print(f"sigma_min: {sigma_min}, sigma_max: {sigma_max}")
    w = len(latents[0, 0, 0, :])
    patches = w // psize + 1
    spaced = np.linspace(0, (patches - 1) * psize, patches, dtype=int)
    x_init = inverseop.adjoint(measurement).detach()
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
    t_steps = (sigma_max ** (1/rho) + step_indices / (num_steps-1) * (sigma_min ** (1/rho) - sigma_max ** (1/rho))) ** rho
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])
    
    # comment out for conditional
    # x_init = sigma_max * torch.randn_like(x_init).cuda()
    x = torch.nn.functional.pad(x_init, (pad, pad, pad, pad), "constant", 0).requires_grad_()
    print(f"x initial shape: {x.shape}")
    for i, (t_cur, t_next) in tqdm.tqdm(enumerate(zip(t_steps[:-1], t_steps[1:]))):
        alpha = 0.5 * t_cur ** 2
        for j in range(10):
            indices = getIndices(spaced, patches, pad, psize)
            
            x_cplx = x
            x_real = torch.view_as_real(x_cplx.squeeze(1)).permute(0, 3, 1, 2)

            D_real = denoisedFromPatches(net, x_real, t_cur, latents_pos, None, indices, t_goal=0, wrong=False)
            D_cplx = torch.complex(D_real[:, 0], D_real[:, 1]).unsqueeze(1)  # Shape: [B, H, W]

            score = (D_cplx - x_cplx) / t_cur ** 2
            z = randn_like(x)
            
            x0hat = D_cplx
            norm_grad = measurement_cond_fn(measurement, x, x0hat, inverseop, pad=pad, w=w)
            x_cplx = x_cplx - zeta * norm_grad
            
            print("zeta: ", zeta)
            print("norm_grad", np.linalg.norm(norm_grad.cpu().flatten()))
            print("x", np.linalg.norm(x.cpu().detach().numpy().flatten()))
            # print(f"rmse: {np.linalg.norm(clean.cpu().numpy() - x.cpu().detach().numpy())/np.linalg.norm(clean.cpu().numpy())}")
            
            x = x_cplx
            if i < num_steps - 1:
                x = x + alpha/2 * score + torch.sqrt(alpha) * z
            else:
                x = x + alpha/2 * score
        if i % 2 == 0 or i == num_steps - 1:
            # print(f"Correct size: {x_init.squeeze(1).shape}, clean: {clean.squeeze(1).shape}")
            # Fix: crop spatial dimensions (dim 2 and 3) not dim 1.
            # print(f"current size: {x[:, :, pad:pad+w, pad:pad+w].detach().squeeze(1).shape}")
            makeFigures(x_init.squeeze(1), x[:, :, pad:pad+w, pad:pad+w].squeeze(1).detach(), clean.squeeze(1), i)
    return x.detach()



@torch.no_grad()
def dps_uncond(
    net,
    batch_size=1,
    resolution=384,
    psize=96,
    pad=96,                 # If you trained with padding, keep it; otherwise 0
    num_steps=50,
    sigma_min=0.003,
    sigma_max=10,
    rho=7,
    device='cuda',
    randn_like=torch.randn_like,
):
    """
    Unconditional generation with a patch-based denoising approach (similar to your original dps),
    but WITHOUT measurement consistency or extra MRI logic.

    - net: your trained diffusion model (expects real+imag or however your channels are arranged).
    - batch_size, channels, resolution: the shape of the images you want to sample.
    - psize, pad: if you still want to do patch-based denoising, you can keep these.
    - num_steps, sigma_min, sigma_max, rho: define the noise schedule and # of sampling steps.
    - device: 'cuda' or 'cpu'.
    """

    # Switch to eval mode (so no dropout, etc.).
    net.eval()

    shape = (batch_size, 1, resolution, resolution)

    x_init = torch.zeros(shape, dtype=torch.complex64, device=device)  # or you can skip x_init entirely
    x = sigma_max * torch.randn_like(x_init)
    
    # latents = torch.randn([batch_size, 1, resolution, resolution], device=device)
    # If you do zero padding:
    if pad > 0:
        x = F.pad(x, (pad, pad, pad, pad), 'constant', 0)

    # ---------------------------------------------------------
    # 2) Karras-style (power-law) noise schedule
    #    t_steps goes from sigma_max down to sigma_min in num_steps steps
    # ---------------------------------------------------------
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=device)
    t_steps = (
        sigma_max ** (1 / rho)
        + (step_indices / (num_steps - 1)) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
    ) ** rho

    # Round them if you use net.round_sigma etc. Then add a final zero:
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

    # w = len(latents[0, 0, 0, :])
    patches = (resolution // psize) + 1  # if still doing patch-based
    spaced = np.linspace(0, (patches - 1) * psize, patches, dtype=int)
    
    x_start = 0
    y_start = 0
    resolution = resolution + 2*pad
    x_pos = torch.arange(x_start, x_start+resolution).view(1, -1).repeat(resolution, 1)
    y_pos = torch.arange(y_start, y_start+resolution).view(-1, 1).repeat(1, resolution)
    x_pos = (x_pos / (resolution - 1) - 0.5) * 2.
    y_pos = (y_pos / (resolution - 1) - 0.5) * 2.
    latents_pos = torch.stack([x_pos, y_pos], dim=0).to(device)
    latents_pos = latents_pos.unsqueeze(0).repeat(1, 1, 1, 1)
    
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        print("iter ", i)
        # Step size "alpha" (like your original code):
        alpha = 0.5 * t_cur ** 2
        
        # changed from 10 to 2 for speed
        for j in range(2):
            # If you're still using your patch-based denoisedFromPatches:
            indices = getIndices(spaced, patches, pad, psize)  # presumably your own function

            x_ri = torch.view_as_real(x.squeeze(1)).permute(0, 3, 1, 2)  # Original logic
            # print(f"x_ri shape: {x_ri.shape}")
            D_ri = denoisedFromPatches(net, x_ri, t_cur, latents_pos, None,  
                                       indices, t_goal=0, wrong=False)

            # Merge back to complex if needed:
            D = torch.complex(D_ri[:, 0], D_ri[:, 1])  # shape [B,H,W]
            D = D.unsqueeze(1)  # shape [B,1,H,W]

            # Score = (D - x) / sigma^2
            score = (D - x) / (t_cur ** 2)
            z = randn_like(x)

            # Euler-like update:
            if i < num_steps - 1:
                x = x + alpha/2 * score + torch.sqrt(alpha) * z
            else:
                # Final step => no extra noise
                x = x + alpha/2 * score

    # ---------------------------------------------------------
    # 4) Done. Crop out padding if you used it.
    # ---------------------------------------------------------
    if pad > 0:
        x = x[:, :, pad:-pad, pad:-pad]

    print(f"output shape: {x.shape}")
    return x.detach()

# def measurement_cond_fn(ksp_measured, x_prev, x0hat, inverseop, pad=24, w=256):
#     print(f"x0hat_input dim: {x0hat.shape}")
#     pred_kspace = inverseop.forward(x0hat)
#     print(f"pred_kspace dim: {pred_kspace.shape}")
#     difference = ksp_measured - pred_kspace
#     norm = torch.linalg.norm(difference)
#     norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]
#     # difference = measurement - inverseop.A(x0hat[:,pad:pad+w, pad:pad+w]).to(dtype=torch.float32)
#     # norm = torch.linalg.norm(difference)
#     # norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]
#     return norm_grad
#
# def dps(net, latents, latents_pos, inverseop, measurement=None, randn_like = torch.randn_like, num_steps=18,
#         clean=None, sigma_min=0.005, sigma_max=0.05, rho=7, zeta=0.3, pad=0, psize=64,
#         S_churn=0, S_min=0, S_max=float('inf'), S_noise=1,):

#     w = len(latents[0,0,0,:])
#     patches = w // psize 
#     spaced = np.linspace(0, (patches-1)*psize, patches, dtype=int)

#     x_init = inverseop.adjoint(measurement).detach()
#     print(f"x init RMSE: {torch.norm(x_init - clean) / torch.norm(clean)}")
#     print(f"x init and x initial shape: {x_init.shape}")
#     step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
#     t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
#     t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

#     x = sigma_max * torch.randn_like(x_init).cuda()
#     # pad = 0
#     x = torch.nn.functional.pad(x_init, (0, 0, 0, 0), "constant", 0).requires_grad_()

#     for i, (t_cur, t_next) in tqdm.tqdm(enumerate(zip(t_steps[:-1], t_steps[1:]))):
#         alpha = 0.5 * t_cur ** 2

#         for j in range(10):
#             indices = getIndices(spaced, patches, pad, psize)

#             plotter(x.detach().squeeze(1), "x_beginning")
#             print(f"x.shape before view_as_real: {x.shape}, x dtype: {x.dtype}")
            
#             if pad > 0: 
#                 x_padded = torch.nn.functional.pad(x, (psize, psize, psize, psize), "constant", 0)
#             else:
#                 x_padded = x

#             # # Ensure x is properly shaped before view_as_real
#             if x_padded.dim() == 4 and x_padded.shape[1] == 1:  # If shape is [B, 1, H, W]
#                 x_padded = x_padded.squeeze(1)  # Convert to [B, H, W]

#             # Convert to real-imaginary representation for model input
#             real_imag_tensor = torch.view_as_real(x_padded.squeeze(1)).permute(0, 3, 1, 2)  # Shape: [B, 2, H, W]
#             print(f"x_padded into network: {real_imag_tensor.shape}")

#             # Pass through the denoising model
#             D_padded = denoisedFromPatches(net, real_imag_tensor, t_cur, latents_pos, None, indices, t_goal=0, wrong=False)
#             # D = torch.squeeze(D, dim=0)
#             print(f"Out of network (D_padded): {D_padded.shape}, dtype: {D_padded.dtype}")
            
#             if pad > 0:
#                 D_cropped = D_padded[:, :, psize:-psize, psize:-psize]
#             else:
#                 D_cropped = D_padded

            
#             if D_cropped.dim() == 3:
#                 D_cropped = D_cropped.unsqueeze(0)  # Ensure [1, 2, H, W]

#             D = torch.complex(D_cropped[:, 0], D_cropped[:, 1])  # Shape: [B, H, W]
#             # if D.dim() == 3:
#             #     D = D.unsqueeze(0)  # Ensure [1, 2, H, W]
#             print(f"D before plotter: {D.shape}, dtype: {D.dtype}")

#             plotter(torch.abs(D).squeeze(0).squeeze(0).detach(), "nn_output")
#             print(f"D to complex dim: {D.shape}, {D.dtype}, x dim {x.shape}")
#             # Compute score in complex form
#             score = (D - x) / t_cur ** 2
#             z = randn_like(x)

#             x0hat = D
#             x0hat_realimag = torch.view_as_real(x0hat).permute(0, 3, 1, 2)  # Convert back to [B, 2, H, W]

#             # pass the adjoint of the fs_ksp as the x0hat_realimg
#             # x0hat = inverseop.adjoint(measurement)
#             # x0hat = x0hat.clone().detach().requires_grad_()
#             # x0hat_realimag = torch.view_as_real(x0hat.squeeze(1)).permute(0, 3, 1, 2)  # Shape: [B, 2, H, W]

#             norm_grad = measurement_cond_fn(measurement, x, x0hat_realimag, inverseop, pad=pad)
#             x = x - zeta * norm_grad

#             print("zeta: ", zeta)
#             print("norm_grad", np.linalg.norm(norm_grad.cpu().flatten()))
#             print("x", np.linalg.norm(x.cpu().detach().numpy().flatten()))
#             print(f"rmse: {np.linalg.norm(clean.cpu().numpy() - x.cpu().detach().numpy())/np.linalg.norm(clean.cpu().numpy())}")

#             # Ensure x stays complex after the update
#             if i < num_steps - 1:
#                 x = x + alpha / 2 * score + torch.sqrt(alpha) * z
#             else:
#                 x = x + alpha / 2 * score
            
#             # print(f"x end shape: {x}")

#         if i % 2 == 0 or i == num_steps - 1:
#             print(f"Correct sizE: {x_init.squeeze(1).shape}, clean: {clean.squeeze(1).shape}")
#             print(f"current size: {x.detach().squeeze(1).shape}")
#             makeFigures(x_init.squeeze(1), x.detach().squeeze(1), clean.squeeze(1), i)

#     return x.detach()

def dps_debug(net, latents, latents_pos, inverseop, measurement=None, randn_like=torch.randn_like, num_steps=18,
        clean=None, sigma_min=0.005, sigma_max=0.05, rho=7, zeta=0.3, pad=0, psize=64,
        S_churn=0, S_min=0, S_max=float('inf'), S_noise=1,):

    # Same initialization as before
    x_init = inverseop.adjoint(measurement).detach()
    init_rmse = torch.norm(x_init - clean) / torch.norm(clean)
    print(f"Initial RMSE: {init_rmse}")
    
    # Setup as before
    w = len(latents[0,0,0,:])
    patches = w // psize 
    spaced = np.linspace(0, (patches-1)*psize, patches, dtype=int)
    
    # Time steps
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])
    pad = 0
    x = torch.nn.functional.pad(x_init, (pad, pad, pad, pad), "constant", 0).requires_grad_()
    
    # Just run one iteration for debugging
    t_cur, t_next = t_steps[0], t_steps[1]
    alpha = 0.5 * t_cur ** 2
    
    # Get patches
    indices = getIndices(spaced, patches, pad, psize)
    
    # Prepare input for diffusion model
    if x.dim() == 4 and x.shape[1] == 1:
        x_squeezed = x.squeeze(1)
    else:
        x_squeezed = x
    
    real_imag_tensor = torch.view_as_real(x_squeezed).permute(0, 3, 1, 2)
    
    # Save pre-diffusion image
    x_before_diffusion = x.clone().detach()
    before_diffusion_rmse = torch.norm(x_before_diffusion - clean) / torch.norm(clean)
    print(f"RMSE before diffusion: {before_diffusion_rmse}")
    
    # Run diffusion model
    D = denoisedFromPatches(net, real_imag_tensor, t_cur, latents_pos, None, indices, t_goal=0, wrong=False)
    D = torch.squeeze(D, dim=0)
    if D.dim() == 3:
        D = D.unsqueeze(0)
    
    # Convert back to complex
    D_complex = torch.complex(D[:, 0], D[:, 1])
    
    # Save post-diffusion image (before any other processing)
    post_diffusion_rmse = torch.norm(D_complex - clean) / torch.norm(clean)
    print(f"RMSE after diffusion only: {post_diffusion_rmse}")
    
    # Calculate score
    score = (D_complex - x) / t_cur ** 2
    
    # Prepare for measurement consistency 
    x0hat = D_complex
    x0hat_realimag = torch.view_as_real(x0hat).permute(0, 3, 1, 2)
    
    # Save image after diffusion step (before measurement conditioning)
    x_after_diffusion = x.clone().detach()
    x_after_diffusion_rmse = torch.norm(x_after_diffusion - clean) / torch.norm(clean)
    print(f"RMSE after diffusion update: {x_after_diffusion_rmse}")
    
    # Apply measurement conditioning
    norm_grad = measurement_cond_fn(measurement, x, x0hat_realimag, inverseop, pad=pad)
    
    # Save gradient norm
    grad_norm = torch.norm(norm_grad)
    print(f"Measurement gradient norm: {grad_norm}")
    
    # Apply gradient step
    x_after_measurement = x - zeta * norm_grad
    after_measurement_rmse = torch.norm(x_after_measurement - clean) / torch.norm(clean)
    print(f"RMSE after measurement update only: {after_measurement_rmse}")
    
    # Apply diffusion update
    x_after_both = x_after_measurement + alpha / 2 * score + torch.sqrt(alpha) * randn_like(x)
    after_both_rmse = torch.norm(x_after_both - clean) / torch.norm(clean)
    print(f"RMSE after both updates: {after_both_rmse}")
    
    return x_init

"""
x_cur = x_next
x_cur = x_cur.requires_grad_() #starting grad tracking with the noised img

# Increase noise temporarily.
gamma = min(S_churn / num_steps, np.sqrt(2) - 1) if S_min <= sigma(t_cur) <= S_max else 0
t_hat = sigma_inv(net.round_sigma(sigma(t_cur) + gamma * sigma(t_cur)))
x_hat = s(t_hat) / s(t_cur) * x_cur + (sigma(t_hat) ** 2 - sigma(t_cur) ** 2).clip(min=0).sqrt() * s(t_hat) * S_noise * randn_like(x_cur)

# Euler step on Prior.
h = t_next - t_hat

denoised = net(x_hat / s(t_hat), sigma(t_hat), class_labels).to(torch.float64)
d_cur = (sigma_deriv(t_hat) / sigma(t_hat) + s_deriv(t_hat) / s(t_hat)) * x_hat - sigma_deriv(t_hat) * s(t_hat) / sigma(t_hat) * denoised

# Euler step on liklihood
if l_type == 'DPS':
    E_x_start = (1/s(t_cur))*(x_cur + (s(t_cur)**2)*(denoised-x_cur))
    Ax = mri_inf_utils.forward(x=E_x_start)
elif l_type == 'ALD':
    Ax = mri_inf_utils.forward(x=x_cur)

residual = y - Ax  
residual = residual.reshape(latents.shape[0],-1)
sse_ind = torch.norm(residual,dim=-1)**2
sse = torch.sum(sse_ind)
likelihood_score = torch.autograd.grad(outputs=sse, inputs=x_cur)[0]
x_next = x_hat + h * d_cur - (zeta / torch.sqrt(sse_ind)[:,None,None,None]) * likelihood_score

if task=='mri':
    cplx_recon = mri_transform(x_next) #shape: [B,1,H,W]
    with torch.no_grad():
        nrmse_loss = nrmse(abs(gt_img), abs(cplx_recon))
if verbose:    
    print('Step:%d , Noise LVL: %.3e,  DC Loss: %.3e,  NRMSE: %.3f'%(i, sigma(t_hat), sse.item(), nrmse_loss.item()))

# Cleanup 
x_next = x_next.detach()
x_cur = x_cur.requires_grad_(False)
return x_cur

def mri_transform(x):
    return torch.view_as_complex(x.permute(0,-2,-1,1).contiguous())[:,None,...] #shape: [1,1,H,W]


"""

def langevin(net, latents, latents_pos, inverseop, noisy=None, randn_like = torch.randn_like, num_steps=18,
              clean=None, sigma_min=0.005, sigma_max = 0.05, rho=7, zeta=0.3, pad=64, psize=64,
              S_churn=0, S_min=0, S_max=float('inf'), S_noise=1, ddnm=False):
    w = len(latents[0,0,0,:])
    x_init = torch.clamp(inverseop.Adagger(noisy), min=0, max=1)

    step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    #t_steps = torch.from_numpy(np.geomspace(sigma_max, sigma_min, num=num_steps)).to(latents.device)
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])
    #print(t_steps)
    x = x_init #might initialize with pure noise, depends
    x = torch.nn.functional.pad(x, (pad, pad, pad, pad), "constant", 0)
    x = sigma_max * torch.randn_like(x)

    patches = w // psize + 1
    spaced = np.linspace(0, (patches-1)*psize, patches, dtype=int)
    #print(x.shape)
    for i, (t_cur, t_next) in tqdm.tqdm(enumerate(zip(t_steps[:-1], t_steps[1:]))):
        alpha = 1*t_cur**2
        for j in range(10):
            indices = getIndices(spaced, patches, pad, psize)
            D = denoisedFromPatches(net, torch.unsqueeze(x, 0), t_cur, latents_pos, None, indices, t_goal=0, wrong=False)
            D = torch.squeeze(D, dim=0)
            z = randn_like(x)

            if ddnm:
                Dsmall = D[:,pad:pad+w, pad:pad+w]
                x0hat = inverseop.Adagger(noisy) + Dsmall - inverseop.Adagger(inverseop.A(Dsmall))
                x0hat = torch.nn.functional.pad(x0hat, (pad, pad, pad, pad), "constant", 0)
                score = (x0hat-x)/t_cur**2
            else:
                score = (D-x)/t_cur**2
                Ainput = noisy-inverseop.A(x[:,pad:pad+w, pad:pad+w].to(dtype=torch.float32))
                stepsize = zeta/torch.norm(Ainput)* min(40, t_cur*200)
                x[:,pad:pad+w, pad:pad+w] += stepsize * inverseop.AT(Ainput)

            if i < num_steps - 1:
                x = x + alpha/2 * score + torch.sqrt(alpha) * z
            else:
                x = x + alpha/2 * score
        if i%2 == 0 or i == num_steps-1:
            makeFigures(x_init, x[:,pad:pad+w, pad:pad+w], clean, i)
    return x

def make_figures_new(noisy2, denoised2, orig2, i,
                 save_path='/home/rohan/ct_data/results_ct_rerun_jan22/', 
                 file_name=None):
    
    # Process each tensor (taking the absolute value and squeezing the batch dimension)
    noisy_mag = torch.abs(noisy2.squeeze(0))
    denoised_mag = torch.abs(denoised2.squeeze(0))
    orig_mag = torch.abs(orig2.squeeze(0))

    # Convert processed images to NumPy arrays and clip to [0,1] range for visualization.
    noisy_np = np.clip(noisy_mag.cpu().numpy(), 0, 1)
    denoised_np = np.clip(denoised_mag.cpu().numpy(), 0, 1)
    orig_np = np.clip(orig_mag.cpu().numpy(), 0, 1)

    # Calculate PSNR metrics.
    # noisy_psnr = psnr(noisy_np, orig_np, data_range=1)
    # denoised_psnr = psnr(denoised_np, orig_np, data_range=1)

    # Set up the figure with 3 subplots.
    fig, axs = plt.subplots(1, 3, figsize=(12, 6))

    axs[0].imshow(noisy_np, cmap='gray', aspect='auto')
    axs[0].axis('off')
    axs[0].set_title(f"FBP Recon\nPSNR:")

    axs[1].imshow(denoised_np, cmap='gray', aspect='auto')
    axs[1].axis('off')
    axs[1].set_title(f"Diffusion Recon\nPSNR:")

    axs[2].imshow(orig_np, cmap='gray', aspect='auto')
    axs[2].axis('off')
    axs[2].set_title("Ground Truth")

    # Create filename if one is not provided.
    if file_name is None:
        file_name = f"{i}_019_patch.png"
    final_save_path = os.path.join(save_path, file_name)
    
    # Save and display the final figure.
    plt.savefig(final_save_path)
    plt.show()
    plt.close('all')
    
# def dps2(net, latents, latents_pos, inverseop, measurement=None, randn_like=torch.randn_like, num_steps=18,
#          clean=None, sigma_min=0.005, sigma_max=0.05, rho=7, zeta=0.3, pad=96, psize=64,
#          S_churn=0, S_min=0, S_max=float('inf'), S_noise=1):
#     """
#     Diffusion-based reconstruction for MRI.

#     The initial reconstruction (via the adjoint operator) is padded to the 
#     trained resolution (using pad=96), and the diffusion model works on this padded image.
#     In each iteration the denoising network is applied to the padded image without cropping,
#     and measurement consistency is enforced directly within the loop.
#     """
#     # Print the sigma range being used.
#     print(f"sigma_min: {sigma_min}, sigma_max: {sigma_max}")

#     # Determine the width (w) of the true image from the latent dimensions.
#     w = len(latents[0, 0, 0, :])
#     print(f"True image width (w): {w}")

#     # Compute the number of patches for the given patch size and create spatial indices.
#     patches = w // psize + 1
#     spaced = np.linspace(0, (patches - 1) * psize, patches, dtype=int)
#     print(f"Number of patches: {patches}, spaced indices: {spaced}")

#     # Compute the initial reconstruction using the adjoint operator, and detach from the graph.
#     x_init = inverseop.adjoint(measurement).detach()  # Expected shape: [B, 1, w, w]
#     print(f"Shape of x_init (before padding): {x_init.shape}")

#     # Create the time steps for the diffusion process.
#     step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
#     t_steps = (sigma_max ** (1/rho) + step_indices / (num_steps - 1) *
#                (sigma_min ** (1/rho) - sigma_max ** (1/rho))) ** rho
#     # Append a terminal time of zero for the final step.
#     t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])
#     print(f"Computed time steps: {t_steps}")

#     # Optionally, you can replace x_init with a random initialization (conditional version commented out)
#     # x_init = sigma_max * torch.randn_like(x_init).cuda()

#     # Pad the initial reconstruction so that it matches the trained resolution.
#     x = torch.nn.functional.pad(x_init, (pad, pad, pad, pad), "constant", 0).requires_grad_()
#     print(f"Shape of x after padding: {x.shape}")

#     # Outer loop: Iterate through each diffusion time step.
#     for i, (t_cur, t_next) in tqdm.tqdm(enumerate(zip(t_steps[:-1], t_steps[1:])), total=len(t_steps)-1):
#         print(f"\n--- Diffusion step {i+1}/{num_steps} ---")
#         print(f"Time step: t_cur = {t_cur:.6f}, t_next = {t_next:.6f}")
#         alpha = 0.5 * t_cur ** 2

#         # Inner loop: Multiple iterations (e.g., for gradient refinement) per time step.
#         for j in range(10):
#             print(f"  Inner iteration {j+1}")

#             # Get patch indices for the current update.
#             indices = getIndices(spaced, patches, pad, psize)
#             print(f"    Patch indices: {indices}")

#             # Convert the padded image x from complex to a real-valued representation.
#             x_cplx = x
#             # Convert complex tensor to real tensor: shape becomes [B, H, W, 2]. Permute it into [B, 2, H, W]
#             x_real = torch.view_as_real(x_cplx.squeeze(1)).permute(0, 3, 1, 2)
#             print(f"    x_real shape (pre-denoising): {x_real.shape}")

#             # Denoising network: Process the patches to get a denoised result.
#             D_real = denoisedFromPatches(net, x_real, t_cur, latents_pos, None, indices, t_goal=0, wrong=False)
#             print(f"    D_real shape: {D_real.shape}")

#             # Reconstruct a complex tensor from the two-channel output.
#             D_cplx = torch.complex(D_real[:, 0], D_real[:, 1]).unsqueeze(1)  # Expected shape: [B, 1, H_padded, W_padded]
#             print(f"    D_cplx shape: {D_cplx.shape}")

#             # Compute the diffusion score.
#             score = (D_cplx - x_cplx) / t_cur ** 2
#             print(f"    Score computed with shape: {score.shape}")

#             # Add stochastic noise.
#             z = randn_like(x)

#             # Prepare a predicted reconstruction from D_cplx.
#             x0hat = D_cplx
#             # Convert the complex tensor to a real-valued tensor.
#             x0hat_ri = torch.view_as_real(x0hat).squeeze(1).permute(0, 3, 1, 2)
#             # If padding is applied, crop out the central region corresponding to the true image.
#             cropped_x0hat = x0hat_ri if pad == 0 else x0hat_ri[:, :, pad:pad+w, pad:pad+w]
#             print(f"    Cropped x0hat shape: {cropped_x0hat.shape} (Expected: [{x0hat_ri.shape[0]}, {x0hat_ri.shape[1]}, {w}, {w}])")

#             # Apply the forward operator to simulate k-space data from the cropped image.
#             pred_kspace = inverseop.forward(cropped_x0hat, pad)
#             print(f"    pred_kspace shape: {pred_kspace.shape}")

#             # Compute the difference between the actual measurement and the predicted k-space data.
#             difference = measurement - pred_kspace
#             norm = torch.linalg.norm(difference)
#             # Compute the gradient of the norm with respect to x.
#             norm_grad = torch.autograd.grad(outputs=norm, inputs=x)[0]
#             print(f"    Norm of measurement difference: {norm.item():.4f}")
#             print(f"    L2 norm of norm_grad: {torch.linalg.norm(norm_grad).item():.4f}")

#             # Apply a gradient step to enforce measurement consistency.
#             x_cplx = x_cplx - zeta * norm_grad
#             print(f"    After consistency update, x_cplx L2 norm: {torch.linalg.norm(x_cplx).item():.4f}")

#             # Diffusion update: apply denoising score and noise.
#             x = x_cplx
#             if i < num_steps - 1:
#                 x = x + (alpha/2) * score + torch.sqrt(alpha) * z
#             else:
#                 x = x + (alpha/2) * score
#             print(f"    After diffusion update, x L2 norm: {torch.linalg.norm(x).item():.4f}")

#         # Every two outer iterations (or on the final step), save a debug image.
#         if i % 2 == 0 or i == num_steps - 1:
#             # Crop out the valid region from the padded x for display.
#             x_plot = x[:, :, pad:pad+w, pad:pad+w].squeeze(1).detach()
#             # Compute the magnitude of the complex image.
#             denoised_mag = torch.abs(x_plot.squeeze(0))
#             denoised_np = np.clip(denoised_mag.cpu().numpy(), 0, 1)
#             print(f"Plotting debug image at diffusion step {i}: shape = {denoised_np.shape}")
#             # Save the debug image.
#             final_save_path = os.path.join("/home/rohan/ct_data/results_ct_rerun_jan22/", f"{i}_dpsdebug.png")
#             import matplotlib.pyplot as plt  # In case plt is not already imported.
#             plt.figure()
#             plt.imshow(denoised_np, cmap='gray', aspect='auto')
#             plt.title(f"DPS Debug Step {i}")
#             plt.savefig(final_save_path)
#             plt.close()
#             print(f"Saved debug plot to {final_save_path}")

#     # Return the final reconstructed image without gradients.
#     return x.detach()

 
# def dps2(net, latents, latents_pos, inverseop, measurement=None, randn_like=torch.randn_like, num_steps=18,
#         clean=None, sigma_min=0.005, sigma_max=0.05, rho=7, zeta=0.3, pad=96, psize=64,
#         S_churn=0, S_min=0, S_max=float('inf'), S_noise=1):
#     """
#     Diffusion-based reconstruction for MRI.
    
#     The initial reconstruction (via the adjoint operator) is padded to the 
#     trained resolution (using pad=96), and the diffusion model works on this padded image.
#     In each iteration the denoising network is applied to the padded image without cropping,
#     and measurement consistency is enforced directly within the loop.
#     """
#     print(f"sigma_min: {sigma_min}, sigma_max: {sigma_max}")
#     w = len(latents[0, 0, 0, :])
#     patches = w // psize + 1
#     spaced = np.linspace(0, (patches - 1) * psize, patches, dtype=int)
#     x_init = inverseop.adjoint(measurement).detach()
#     step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
#     t_steps = (sigma_max ** (1/rho) + step_indices / (num_steps-1) * (sigma_min ** (1/rho) - sigma_max ** (1/rho))) ** rho
#     t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])
    

#     # comment out for conditional
#     # x_init = sigma_max * torch.randn_like(x_init).cuda()
#     x = torch.nn.functional.pad(x_init, (pad, pad, pad, pad), "constant", 0).requires_grad_()
#     print(f"x initial shape: {x.shape}")
#     for i, (t_cur, t_next) in tqdm.tqdm(enumerate(zip(t_steps[:-1], t_steps[1:]))):
#         alpha = 0.5 * t_cur ** 2
#         for j in range(10):
#             indices = getIndices(spaced, patches, pad, psize)
            
#             x_cplx = x
#             x_real = torch.view_as_real(x_cplx.squeeze(1)).permute(0, 3, 1, 2)

#             D_real = denoisedFromPatches(net, x_real, t_cur, latents_pos, None, indices, t_goal=0, wrong=False)
#             D_cplx = torch.complex(D_real[:, 0], D_real[:, 1]).unsqueeze(1)  # Shape: [B, H, W]

#             score = (D_cplx - x_cplx) / t_cur ** 2
#             z = randn_like(x)
            
#             x0hat = D_cplx
            
#             x0hat_ri = torch.view_as_real(x0hat).squeeze(1).permute(0, 3, 1, 2)
#             cropped_x0hat = x0hat_ri if pad == 0 else x0hat_ri[:, :, pad:pad+w, pad:pad+w]
            
#             pred_kspace = inverseop.forward(cropped_x0hat)

#             difference = measurement - pred_kspace
#             norm = torch.linalg.norm(difference)
#             norm_grad = torch.autograd.grad(outputs=norm, inputs=x)[0]
            
#             # Apply gradient step for measurement consistency
#             x_cplx = x_cplx - zeta * norm_grad
            
#             print("zeta: ", zeta)
#             print("norm_grad", np.linalg.norm(norm_grad.cpu().flatten()))
#             print("x", np.linalg.norm(x.cpu().detach().numpy().flatten()))
#             # print(f"rmse: {np.linalg.norm(clean.cpu().numpy() - x.cpu().detach().numpy())/np.linalg.norm(clean.cpu().numpy())}")
            
#             x = x_cplx
#             if i < num_steps - 1:
#                 x = x + alpha/2 * score + torch.sqrt(alpha) * z
#             else:
#                 x = x + alpha/2 * score
                
#         if i % 2 == 0 or i == num_steps - 1:
#             # print(f"Correct size: {x_init.squeeze(1).shape}, clean: {clean.squeeze(1).shape}")
#             # Fix: crop spatial dimensions (dim 2 and 3) not dim 1.
#             # print(f"current size: {x[:, :, pad:pad+w, pad:pad+w].detach().squeeze(1).shape}")
#             x_plot = x.squeeze(1).detach()
#             denoised_mag = torch.abs(x_plot.squeeze(0))
#             denoised_np = np.clip(denoised_mag.cpu().numpy(), 0, 1)
#             print(f"plotting shape: {denoised_np.shape}")
#             final_save_path = os.path.join("/home/rohan/ct_data/results_ct_rerun_jan22/", f"{i}_dpsdebug.png")
#             plt.figure()
#             plt.imshow(denoised_np, cmap='gray', aspect='auto')
#             plt.savefig(final_save_path)
#             # make_figures_new(x_init.squeeze(1), x.squeeze(1).detach(), clean.squeeze(1), i, file_name=f"{i}_dpsdebug.png")
            
#     return x.detach()

# def dps2(net, latents, latents_pos, inverseop, measurement=None, randn_like=torch.randn_like, num_steps=18,
#          clean=None, sigma_min=0.005, sigma_max=0.05, rho=7, zeta=0.3, pad=96, psize=64,
#          S_churn=0, S_min=0, S_max=float('inf'), S_noise=1):
#     """
#     Diffusion-based reconstruction for MRI.

#     The initial reconstruction (via the adjoint operator) is padded to the 
#     trained resolution (using pad=96), and the diffusion model works on this padded image.
#     In each iteration the denoising network is applied to the padded image without cropping,
#     and measurement consistency is enforced directly within the loop.
#     """
#     # Print the sigma range being used.
#     print(f"sigma_min: {sigma_min}, sigma_max: {sigma_max}")

#     # Determine the width (w) of the true image from the latent dimensions.
#     w = len(latents[0, 0, 0, :])
#     print(f"True image width (w): {w}")

#     # Compute the number of patches for the given patch size and create spatial indices.
#     patches = w // psize + 1
#     spaced = np.linspace(0, (patches - 1) * psize, patches, dtype=int)
#     print(f"Number of patches: {patches}, spaced indices: {spaced}")

#     # Compute the initial reconstruction using the adjoint operator, and detach from the graph.
#     x_init = inverseop.adjoint(measurement).detach()  # Expected shape: [B, 1, w, w]
#     print(f"Shape of x_init (before padding): {x_init.shape}")

#     # Create the time steps for the diffusion process.
#     step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
#     t_steps = (sigma_max ** (1/rho) + step_indices / (num_steps - 1) *
#                (sigma_min ** (1/rho) - sigma_max ** (1/rho))) ** rho
#     # Append a terminal time of zero for the final step.
#     t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])
#     print(f"Computed time steps: {t_steps}")

#     # Optionally, you can replace x_init with a random initialization (conditional version commented out)
#     # x_init = sigma_max * torch.randn_like(x_init).cuda()

#     # Pad the initial reconstruction so that it matches the trained resolution.
#     x = torch.nn.functional.pad(x_init, (pad, pad, pad, pad), "constant", 0).requires_grad_()
#     print(f"Shape of x after padding: {x.shape}")

#     # Outer loop: Iterate through each diffusion time step.
#     for i, (t_cur, t_next) in tqdm.tqdm(enumerate(zip(t_steps[:-1], t_steps[1:])), total=len(t_steps)-1):
#         print(f"\n--- Diffusion step {i+1}/{num_steps} ---")
#         print(f"Time step: t_cur = {t_cur:.6f}, t_next = {t_next:.6f}")
#         alpha = 0.5 * t_cur ** 2

#         # Inner loop: Multiple iterations (e.g., for gradient refinement) per time step.
#         for j in range(10):
#             print(f"  Inner iteration {j+1}")

#             # Get patch indices for the current update.
#             indices = getIndices(spaced, patches, pad, psize)
#             # print(f"    Patch indices: {indices}")

#             # Convert the padded image x from complex to a real-valued representation.
#             x_cplx = x
#             # Convert complex tensor to real tensor: shape becomes [B, H, W, 2]. Permute it into [B, 2, H, W]
#             x_real = torch.view_as_real(x_cplx.squeeze(1)).permute(0, 3, 1, 2)
#             print(f"    x_real shape (pre-denoising): {x_real.shape}")

#             dplot(torch.complex(x_real[:, 0], x_real[:, 1]), f"{i}_{j}_a_x_model_in_iter")
#             # Denoising network: Process the patches to get a denoised result.
#             D_real = denoisedFromPatches(net, x_real, t_cur, latents_pos, None, indices, t_goal=0, wrong=False)
            
#             dplot(torch.complex(D_real[:, 0], D_real[:, 1]), f"{i}_{j}_b_D_model_out_iter")
            
#             print(f"    D_real shape: {D_real.shape}")

#             # Reconstruct a complex tensor from the two-channel output.
#             D_cplx = torch.complex(D_real[:, 0], D_real[:, 1]).unsqueeze(1)  # Expected shape: [B, 1, H_padded, W_padded]
#             print(f"    D_cplx shape: {D_cplx.shape}")

#             # Compute the diffusion score.
#             score = (D_cplx - x_cplx) / t_cur ** 2
#             print(f"    Score computed with shape: {score.shape}")

#             # Add stochastic noise.
#             z = randn_like(x)

#             # Prepare a predicted reconstruction from D_cplx.
#             x0hat = D_cplx
#             # Convert the complex tensor to a real-valued tensor.
#             x0hat_ri = torch.view_as_real(x0hat).squeeze(1).permute(0, 3, 1, 2)
#             # If padding is applied, crop out the central region corresponding to the true image.
#             cropped_x0hat = x0hat_ri if pad == 0 else x0hat_ri[:, :, pad:pad+w, pad:pad+w]
#             print(f"    Cropped x0hat shape: {cropped_x0hat.shape} (Expected: [{x0hat_ri.shape[0]}, {x0hat_ri.shape[1]}, {w}, {w}])")
            
#             dplot(torch.complex(cropped_x0hat[:, 0], cropped_x0hat[:, 1]), f"{i}_{j}_c_cropped_model_out")

#             pred_kspace = inverseop.forward(cropped_x0hat)
#             print(f"    pred_kspace shape: {pred_kspace.shape}")

#             difference = measurement - pred_kspace
#             norm = torch.linalg.norm(difference)
#             norm_grad = torch.autograd.grad(outputs=norm, inputs=x)[0]
#             print(f"    Norm of measurement difference: {norm.item():.4f}")
#             print(f"    L2 norm of norm_grad: {torch.linalg.norm(norm_grad).item():.4f}")

#             x_cplx = x_cplx - zeta * norm_grad
#             print(f"    After consistency update, x_cplx L2 norm: {torch.linalg.norm(x_cplx).item():.4f}")

#             x = x_cplx
#             if i < num_steps - 1:
#                 x = x + (alpha/2) * score + torch.sqrt(alpha) * z
#             else:
#                 x = x + (alpha/2) * score
            
            
#             dplot(x, f"{i}_{j}_d_completed_x_for")
#             print(f"    After diffusion update, x L2 norm: {torch.linalg.norm(x).item():.4f}")

#         if i % 2 == 0 or i == num_steps - 1:
#             x_plot = x[:, :, pad:pad+w, pad:pad+w].squeeze(1).detach()
#             denoised_mag = torch.abs(x_plot.squeeze(0))
#             denoised_np = np.clip(denoised_mag.cpu().numpy(), 0, 1)
#             print(f"Plotting debug image at diffusion step {i}: shape = {denoised_np.shape}")
#             # Save the debug image.
#             final_save_path = os.path.join("/home/rohan/ct_data/results_ct_rerun_jan22/", f"{i}_dpsdebug.png")
#             import matplotlib.pyplot as plt  # In case plt is not already imported.
#             plt.figure()
#             plt.imshow(denoised_np, cmap='gray', aspect='auto')
#             plt.title(f"DPS Debug Step {i}")
#             plt.savefig(final_save_path)
#             plt.close()
#             print(f"Saved debug plot to {final_save_path}")

#     # Return the final reconstructed image without gradients.
#     return x.detach()

def dps2(net, latents, latents_pos, inverseop, measurement=None, randn_like=torch.randn_like, num_steps=18,
         clean=None, sigma_min=0.005, sigma_max=0.05, rho=7, zeta=0.3, pad=96, psize=64,
         S_churn=0, S_min=0, S_max=float('inf'), S_noise=1, verbose=False):
    """
    Diffusion-based reconstruction for MRI (patch‐based DPS).
    We’ve replaced the measurement‐consistency update with the SSE‑based likelihood gradient.
    """
    
    best_psnr = -1e9
    best_step = -1
    denoisedpsnr = 0.0
    net.eval()
    w = latents.shape[-1]
    patches = w // psize + 1
    spaced = np.linspace(0, (patches - 1) * psize, patches, dtype=int)
    
    if verbose: print(f"True image width (w): {w}")
    if verbose: print(f"Number of patches: {patches}, spaced indices: {spaced}")

    x_init = inverseop.adjoint(measurement).detach()
    if verbose: print(f"Shape of x_init (before padding): {x_init.shape}")

    step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
    t_steps = (sigma_max ** (1/rho) + step_indices / (num_steps - 1) *
               (sigma_min ** (1/rho) - sigma_max ** (1/rho))) ** rho
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

    x = torch.nn.functional.pad(x_init, (pad, pad, pad, pad), "constant", 0) #complex

    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
    #for i, (t_cur, t_next) in tqdm.tqdm(enumerate(zip(t_steps[:-1], t_steps[1:])), total=len(t_steps)-1):
        # print(f"\n--- Diffusion step {i+1}/{num_steps} ---")
        alpha = 0.5 * t_cur ** 2

        for j in range(10):
            # print(10*i + j)
            indices = getIndices(spaced, patches, pad, psize)

            x = x.detach().requires_grad_(True)
            
            # VE Noise injection
            # print(f"t_cur: {t_cur}")
            x_noisy = x + (t_cur * randn_like(x))
            x_real_noisy = torch.view_as_real(x_noisy.squeeze(1)).permute(0, 3, 1, 2)
            
            # Model call
            if verbose: dplot(torch.complex(x_real_noisy[:, 0], x_real_noisy[:, 1]), f"{i}_{j}_a_x_model_in_iter")
            D_real = denoisedFromPatches(net, x_real_noisy, t_cur, latents_pos, None, indices, t_goal=0, wrong=False)
            if verbose: dplot(torch.complex(D_real[:, 0], D_real[:, 1]), f"{i}_{j}_b_D_model_out_iter")

            # score function calculation
            D_cplx = torch.complex(D_real[:, 0], D_real[:, 1]).unsqueeze(1)
            score = (D_cplx - x) / t_cur ** 2
            if verbose: print(f"    Score computed with shape: {score.shape}")

            # ─── SSE-based likelihood gradient (whole-image style) ───
            # build the complex crop just as before
            cropped_x0hat = D_real if pad == 0 else D_real[:, :, pad:pad+w, pad:pad+w]
            if verbose: dplot(torch.complex(cropped_x0hat[:, 0], cropped_x0hat[:, 1]), f"{i}_{j}_c_cropped_model_out")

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

            if verbose: dplot(x, f"{i}_{j}_d_completed_x_for")
            if verbose: print(f"    After diffusion update, x L2 norm: {torch.linalg.norm(x).item():.4f}")

        if i % 2 == 0: 
            _, denoisedpsnr, _, _, _, _ = makeFigures(x_init.squeeze(1), x[:, :, pad:pad+w, pad:pad+w].detach().squeeze(1), clean.squeeze(1), i, plot=False)
            if denoisedpsnr > best_psnr:
                best_psnr = denoisedpsnr
                best_step = i

    return x.detach(), denoisedpsnr, best_psnr, best_step

# def dps_dev(net, latents, latents_pos, inverseop, measurement=None, randn_like=torch.randn_like, num_steps=18,
#          clean=None, sigma_min=0.005, sigma_max=0.05, rho=7, zeta=0.3, pad=96, psize=64,
#          S_churn=0, S_min=0, S_max=float('inf'), S_noise=1, verbose=False):
#     """
#     Diffusion-based reconstruction for MRI (patch‐based DPS).
#     We’ve replaced the measurement‐consistency update with the SSE‑based likelihood gradient.
#     """
    
#     best_psnr = -1e9
#     best_step = -1
#     denoisedpsnr = 0.0
#     net.eval()
#     w = latents.shape[-1]
#     patches = w // psize + 1
#     spaced = np.linspace(0, (patches - 1) * psize, patches, dtype=int)
    
#     if verbose: print(f"True image width (w): {w}")
#     if verbose: print(f"Number of patches: {patches}, spaced indices: {spaced}")

#     x_init = inverseop.adjoint(measurement).detach()
#     if verbose: print(f"Shape of x_init (before padding): {x_init.shape}")

#     step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
#     t_steps = (sigma_max ** (1/rho) + step_indices / (num_steps - 1) *
#                (sigma_min ** (1/rho) - sigma_max ** (1/rho))) ** rho
#     t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

#     x = torch.nn.functional.pad(x_init, (pad, pad, pad, pad), "constant", 0) #complex

#     for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
#     #for i, (t_cur, t_next) in tqdm.tqdm(enumerate(zip(t_steps[:-1], t_steps[1:])), total=len(t_steps)-1):
#         # print(f"\n--- Diffusion step {i+1}/{num_steps} ---")
#         alpha = 0.5 * t_cur ** 2

#         for j in range(10):
#             print(10*i + j)
#             indices = getIndices(spaced, patches, pad, psize)

#             x = x.detach().requires_grad_(True)
            
#             # VE Noise injection
#             # print(f"t_cur: {t_cur}")
#             x_noisy = x + (t_cur * randn_like(x))
#             x_real_noisy = torch.view_as_real(x_noisy.squeeze(1)).permute(0, 3, 1, 2)
            
#             # Model call
#             if verbose: dplot(torch.complex(x_real_noisy[:, 0], x_real_noisy[:, 1]), f"{i}_{j}_a_x_model_in_iter")
#             D_real = denoisedFromPatches(net, x_real_noisy, t_cur, latents_pos, None, indices, t_goal=0, wrong=False)
#             if verbose: dplot(torch.complex(D_real[:, 0], D_real[:, 1]), f"{i}_{j}_b_D_model_out_iter")

#             # score function calculation
#             D_cplx = torch.complex(D_real[:, 0], D_real[:, 1]).unsqueeze(1)
#             score = (D_cplx - x) / t_cur ** 2
#             if verbose: print(f"    Score computed with shape: {score.shape}")

#             # diffusion step 
#             if i < num_steps - 1:
#                 x = x + (alpha/2) * score + torch.sqrt(alpha) * randn_like(x)
#             else:
#                 x = x + (alpha/2) * score

#             if verbose: dplot(x, f"{i}_{j}_d_completed_x_for")
#             if verbose: print(f"    After diffusion update, x L2 norm: {torch.linalg.norm(x).item():.4f}")
        
        
#         x = x.detach().requires_grad_(True)
#         x_real = torch.view_as_real(x.squeeze(1)).permute(0, 3, 1, 2)
#         # crop back to unpadded region
#         cropped = x_real[:, :, pad:pad+w, pad:pad+w]
#         Ax      = inverseop.forward(cropped)             # A(x)
#         resid   = measurement - Ax                       # y − A(x)
#         resid_f = resid.reshape(resid.shape[0], -1)
#         sse_ind = torch.norm(resid_f, dim=-1)**2         # per‐batch SSE
#         sse     = torch.sum(sse_ind)                     # total SSE

#         grad_sse = torch.autograd.grad(outputs=sse, inputs=x)[0]

#         # one gentle global step
#         denom = torch.sqrt(sse_ind)[:, None, None, None]
#         x = x - (zeta / denom) * grad_sse

#         if i % 2 == 0 and i > 50: 
#             _, denoisedpsnr, _, _, _, _ = makeFigures(x_init.squeeze(1), x[:, :, pad:pad+w, pad:pad+w].detach().squeeze(1), clean.squeeze(1), i, plot=True, tag="022_dev")
#             if denoisedpsnr > best_psnr:
#                 best_psnr = denoisedpsnr
#                 best_step = i

#     return x.detach(), denoisedpsnr, best_psnr, best_step

import torch

def prox_data_consistency(
    x_real,          # [B,2,w,w] real‐channels from the patch denoiser
    y,               # [B,coils,w,w] complex k-space measurement
    inverseop,       # your MRI operator with .forward(real→k-space) and .adjoint(k-space→real)
    ζ: float,
    cg_iters: int = 3,
):
    """
    Solve   (I + ζ A^H A) u = x + ζ A^H y
    via cg_iters of conjugate‐gradient in the cropped domain.

    Returns u_real [B,2,w,w].
    """
    # Convert to complex [B,1,w,w]
    x_cplx = torch.complex(x_real[:, 0], x_real[:, 1]).unsqueeze(1)

    # Build RHS:    b = x + ζ A^H y
    Ahy = inverseop.adjoint(y)                 # [B,1,w,w] complex
    b   = x_cplx + ζ * Ahy

    # Initialize
    u    = x_cplx.clone()                       # current estimate
    # residual r = b - (I + ζ A^H A) u
    Au   = inverseop.forward(u.squeeze(1))      # [B,coils,w,w]
    AHAu = inverseop.adjoint(Au).unsqueeze(1)   # [B,1,w,w]
    r    = b - (u + ζ * AHAu)
    p    = r.clone()
    rsold = torch.sum((r.conj() * r).real)

    for _ in range(cg_iters):
        # Compute L·p = p + ζ A^H A p
        Ap_fwd  = inverseop.forward(p.squeeze(1))          # [B,coils,w,w]
        Ap_back = inverseop.adjoint(Ap_fwd).unsqueeze(1)    # [B,1,w,w]
        Lp      = p + ζ * Ap_back

        alpha = rsold / (torch.sum((p.conj() * Lp).real) + 1e-6)
        u     = u + alpha * p
        r     = r - alpha * Lp
        rsnew = torch.sum((r.conj() * r).real)
        if rsnew < 1e-8:
            break
        p     = r + (rsnew/rsold) * p
        rsold = rsnew

    # Convert back to [B,2,w,w] real‐channels and return
    u_real = torch.view_as_real(u.squeeze(1)).permute(0, 3, 1, 2)
    return u_real


def dps_dev(net, latents, latents_pos, inverseop, measurement=None,
            randn_like=torch.randn_like, num_steps=18,
            clean=None, sigma_min=0.005, sigma_max=0.05, rho=7,
            zeta=0.3, pad=96, psize=64,
            S_churn=0, S_min=0, S_max=float('inf'), S_noise=1,
            verbose=False):
    """
    Patch‐based DPS with linear ζ decay and small‐CG proximal steps.
    Returns:
      x_final, last_psnr, best_psnr_overall, best_step_idx
    """
    net.eval()
    w = latents.shape[-1]
    patches = w // psize + 1
    spaced = np.linspace(0, (patches - 1) * psize, patches, dtype=int)

    # ζ schedule endpoints
    ζ_start = zeta
    ζ_end   = 0.2 * zeta

    # Initial guess: zero‐filled adjoint
    x_init = inverseop.adjoint(measurement).detach()      # [B,1,w,w]
    x = torch.nn.functional.pad(x_init, (pad, pad, pad, pad), "constant", 0)

    # Build σ schedule
    t_idx   = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
    t_steps = (sigma_max**(1/rho) +
               t_idx/(num_steps-1)*(sigma_min**(1/rho)-sigma_max**(1/rho)))**rho
    t_steps = torch.cat([net.round_sigma(t_steps),
                         torch.zeros(1, dtype=torch.float64, device=latents.device)])

    best_psnr  = -1e9
    best_step  = -1
    last_psnr  = 0.0

    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        alpha = 0.5 * t_cur**2
        frac  = i / (num_steps - 1)
        ζ_cur = ζ_start + (ζ_end - ζ_start) * frac

        for j in range(10):
            if verbose:
                print(f"Step {i}.{j}")

            # VE‐noise
            x = x.detach().requires_grad_(True)
            x_noisy = x + t_cur * randn_like(x)
            x_real  = torch.view_as_real(x_noisy.squeeze(1)).permute(0,3,1,2)

            # Patch denoiser → complex
            D_real = denoisedFromPatches(
                net, x_real, t_cur, latents_pos, None,
                getIndices(spaced, patches, pad, psize),
                t_goal=0, wrong=False
            )
            D_cplx = torch.complex(D_real[:,0], D_real[:,1]).unsqueeze(1)

            # Score term
            score = (D_cplx - x) / (t_cur**2)

            cropped_x0hat = D_real if pad == 0 else D_real[:, :, pad:pad+w, pad:pad+w]
            # Proximal data consistency on patch‐reconstructed image
            x = prox_data_consistency(
                cropped_x0hat, measurement, inverseop,
                ζ=zeta, cg_iters=3
            )

            x = torch.complex(x_real[:,0], x_real[:,1]).unsqueeze(1)
            
            # Diffusion update
            if i < num_steps - 1:
                x = x + (alpha/2)*score + torch.sqrt(alpha)*randn_like(x)
            else:
                x = x + (alpha/2)*score

        # Late-chain PSNR tracking
        if i % 2 == 0 and i > int(0.9 * num_steps):
            _, last_psnr = makeFigures(
                x_init.squeeze(1),
                x[..., pad:pad+w, pad:pad+w].detach().squeeze(1),
                clean.squeeze(1),
                i, plot=True
            )
            if last_psnr > best_psnr:
                best_psnr = last_psnr
                best_step = i

    return x.detach(), last_psnr, best_psnr, best_step




def dps3(net, latents, latents_pos, inverseop, measurement=None, randn_like=torch.randn_like, num_steps=18,
         clean=None, sigma_min=0.005, sigma_max=0.05, rho=7, zeta=0.3, pad=96, psize=64,
         S_churn=0, S_min=0, S_max=float('inf'), S_noise=1):
    """
    Diffusion-based reconstruction for MRI using a post-update projection to keep the padded region unchanged.

    The initial reconstruction (via the adjoint operator) is padded to the trained resolution (using pad=96).
    The diffusion model works on this padded image, but after each update the padded region (outside the true image)
    is projected (reset) back to its initial state (e.g. zero), so that only the central valid region is updated.
    """
    print(f"sigma_min: {sigma_min}, sigma_max: {sigma_max}")
    
    # Determine the true image width from the latents.
    w = len(latents[0, 0, 0, :])
    print(f"Original image width (derived from latents): {w}")
    patches = w // psize + 1
    spaced = np.linspace(0, (patches - 1) * psize, patches, dtype=int)
    print(f"Number of patches: {patches}, spaced indices: {spaced}")
    
    # Compute the initial reconstruction and pad it.
    x_init = inverseop.adjoint(measurement).detach()  # Expected shape: [B, 1, w, w]
    print(f"Shape of initial reconstruction (x_init): {x_init.shape}")
    x_init_padded = torch.nn.functional.pad(x_init, (pad, pad, pad, pad), mode="constant", value=0)
    print(f"Shape after padding (x_init_padded): {x_init_padded.shape}")
    
    # Start with the padded image and allow gradients.
    x = x_init_padded.clone().requires_grad_()
    print(f"Initial x clone shape: {x.shape}")
    
    # Time step computation.
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
    t_steps = (sigma_max ** (1 / rho) +
               step_indices / (num_steps - 1) *
               (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])
    print(f"Computed time steps: {t_steps}")
    
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        print(f"\n--- Outer Loop Step {i+1}/{num_steps} ---")
        print(f"t_cur: {t_cur}, t_next: {t_next}")
        
        alpha = 0.5 * t_cur ** 2
        for j in range(10):
            print(f"  Inner loop iteration {j+1}")

            # Determine patch indices.
            indices = getIndices(spaced, patches, pad, psize)
            print(f"    Patch indices: {indices}")
            
            # Convert x to a real-valued representation.
            x_cplx = x
            x_real = torch.view_as_real(x_cplx.squeeze(1)).permute(0, 3, 1, 2)
            print(f"    x_real shape (pre-denoising): {x_real.shape}")
            
            # Run denoising on patches.
            D_real = denoisedFromPatches(net, x_real, t_cur, latents_pos, None, indices, t_goal=0, wrong=False)
            print(f"    D_real shape: {D_real.shape}")
            
            D_cplx = torch.complex(D_real[:, 0], D_real[:, 1]).unsqueeze(1)  # Expected shape: [B, 1, H_padded, W_padded]
            print(f"    D_cplx shape: {D_cplx.shape}")
            
            # Compute the score from diffusion model output.
            score = (D_cplx - x_cplx) / t_cur ** 2
            print(f"    Score shape: {score.shape}")
            z = randn_like(x)
            
            # Prepare for measurement consistency:
            # Convert D_cplx to a real-valued representation and crop to the valid region.
            x0hat = D_cplx
            x0hat_ri = torch.view_as_real(x0hat).squeeze(1).permute(0, 3, 1, 2)
            print(f"    x0hat_ri shape before cropping: {x0hat_ri.shape}")
            
            cropped_x0hat = x0hat_ri[..., pad:pad + w, pad:pad + w]
            print(f"    Cropped x0hat shape: {cropped_x0hat.shape} (should be central region of size {w}x{w})")
            
            # Forward operator on the cropped image.
            pred_kspace = inverseop.forward(cropped_x0hat)
            print(f"    pred_kspace shape: {pred_kspace.shape}")
            
            # Measurement consistency.
            difference = measurement - pred_kspace
            norm_val = torch.linalg.norm(difference)
            norm_grad = torch.autograd.grad(outputs=norm_val, inputs=x)[0]
            print(f"    Norm value of difference: {norm_val.item()}")
            print(f"    Norm grad shape: {norm_grad.shape}")
            
            # Update using measurement consistency.
            x_cplx = x_cplx - zeta * norm_grad
            print(f"    After measurement update, x_cplx: min {x_cplx.min().item()}, max {x_cplx.max().item()}")
            
            # Diffusion update.
            x = x_cplx
            if i < num_steps - 1:
                x = x + alpha / 2 * score + torch.sqrt(alpha) * z
            else:
                x = x + alpha / 2 * score
            print(f"    After diffusion update, x: min {x.min().item()}, max {x.max().item()}")
            
            # ------ Projection step: Reset padded regions ------#
            # Create a binary mask for the valid (central) region.
            mask_valid = torch.zeros_like(x)
            mask_valid[..., pad:-pad, pad:-pad] = 1.0
            print(f"    mask_valid unique values: {torch.unique(mask_valid).tolist()}")
            
            # Reset the padded regions to the initial padded image.
            x = mask_valid * x + (1 - mask_valid) * x_init_padded
            print(f"    After projection, x: min {x.min().item()}, max {x.max().item()}")
            # ------------------------------------------------------#
            
        # Optionally, plot every few iterations.
        if i % 2 == 0 or i == num_steps - 1:
            x_plot = x.squeeze(1).detach()
            denoised_mag = torch.abs(x_plot.squeeze(0))
            denoised_np = np.clip(denoised_mag.cpu().numpy(), 0, 1)
            print(f"Plotting image with shape: {denoised_np.shape}")
            final_save_path = os.path.join("/home/rohan/ct_data/results_ct_rerun_jan22/", f"{i}_dpsdebug.png")
            import matplotlib.pyplot as plt  # In case plt is not globally imported.
            plt.figure()
            plt.imshow(denoised_np, cmap='gray', aspect='auto')
            plt.savefig(final_save_path)
            plt.close()
            print(f"Saved debug plot to {final_save_path}")
            
    return x.detach()

def dplot(img, name):
    """
    Plot and save a complex image.
    Handles various input shapes and ensures proper conversion.
    """
    outdir = '/home/rohan/mri/dps_euler/'
    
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
@click.option('--dev',                help='Patch size', metavar='BOOL',                                 type=bool, default=False)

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

def main(network_pkl, image_size, outdir, image_dir, name, views, blursize, scale,channels, sigma, pad, psize, dev,
         device=torch.device('cuda'), **sampler_kwargs):
    # Load network.
    print(f'Loading network from "{network_pkl}"...')
    with dnnlib.util.open_url(network_pkl, verbose=False) as f:
        net = pickle.load(f)['ema'].to(device)
        
    
    num_files = 266
    filepath = "/data/datasets/fastmri/brain_val/32dB/"
    mask_select = 7
    
    # files = os.listdir(image_dir)
    # png_files = [file for file in files if file.endswith('.png')]
    inverseop = InverseOperator(image_size)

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
    # print(f'Generating images to "{outdir}"...')
    totpsnr = 0
    totssim = 0
    psnrarr = []
    ssimarr = []
    
    # test_set = [77]
    test_set = [10, 100, 114, 65]

    #for i in tqdm.tqdm(range(77, num_files)):
    for m in range(len(test_set)):
        i = test_set[m]
        # print("\nValidation Sample " + str(i+1) + ":\n")
        data_file = filepath + f"sample_{i}.pt"
        cont = torch.load(data_file)
        
        gt_img = cont['gt'][None,None,...].cuda() #shape: [1, 1, 384, 384]
        
        dplot(gt_img, "gt_start_1568")
        
        s_maps = fftmod(cont['s_map'])[None,...].cuda()
        fs_ksp = fftmod(cont['ksp'])[None,...].cuda()
        mask_str = f"mask_{mask_select}"
        mask = cont[mask_str][None,...].cuda()
        ksp = mask * fs_ksp
        
        mri_inf_utils = MRI_utils(maps=s_maps, mask=mask)
        
        
        # print("gt_img ", gt_img.shape)
        # print("s_maps ", s_maps.shape)
        # print("fs_ksp ", fs_ksp.shape)
        # print("mask ", mask.shape)
        # print("adj_imag ", adj_img.shape) 
        
        latents = torch.randn([1, channels, image_size, image_size], device=device)
        sampler_kwargs = {key: value for key, value in sampler_kwargs.items() if value is not None}
        # print(f"pad: {pad}, psize: {psize}")
        
        if dev:
            images, denoised_psnr, best_psnr, best_step = dps_dev(net, latents, latents_pos, mri_inf_utils, clean=gt_img, measurement=ksp, pad=pad, psize=psize, **sampler_kwargs)
        
        # images = dps_uncond_edm(net, ksp, gt_img, mri_inf_utils, device=device)
        # images = dps_full(net, latents, latents_pos, mri_inf_utils, measurement=ksp, clean=gt_img, pad=pad, psize=64, **sampler_kwargs)
        images, denoised_psnr, best_psnr, best_step = dps2(net, latents, latents_pos, mri_inf_utils, clean=gt_img, measurement=ksp, pad=pad, psize=psize, **sampler_kwargs)
        
        base    = os.path.basename(network_pkl)        # e.g. "network-snapshot-000650.pkl"
        no_ext  = os.path.splitext(base)[0] 
        echo_ckpt = no_ext.split('-')[-1] 
        print(f"METRICS,{echo_ckpt},{denoised_psnr:.4f},{best_psnr:.4f},{best_step}")     
        
        # samples_cpu = samples_cplx.cpu()
        # wandb_images = []
        # out_dir = '/home/rohan/ct_data/results_ct_rerun_jan22/'
        
        # for i, cplx_im in enumerate(samples_cpu):
        #     mag = torch.abs(cplx_im.squeeze(0)).numpy()
        #     mag_clip = np.clip(mag, 0, 1)
        #     # print(f"mag output: {mag.shape}")
            
        #     plt.figure(figsize=(12, 6))
        #     plt.imshow(mag_clip, cmap='gray')
        #     plt.axis('off')
            
        #     plt.savefig(f"{out_dir}{i}_012_uncond_p32.png")
        #     plt.show()
        #     plt.close('all')

"""        
    for loop in tqdm.tqdm(range(len(png_files))):
        clean = PIL.Image.open(os.path.join(image_dir, png_files[loop]))
        clean = np.asarray(clean)/255
        if channels == 1:
            clean = np.expand_dims(clean, 0)
        elif channels == 3:
            clean = np.transpose(clean, (2,0,1))
        print(clean.min(), clean.max())
        print('clean shape: ', clean.shape)

        print(f'Now doing image "{png_files[loop]}"')

        xclean = torch.from_numpy(clean).cuda()
        noisy_y = inverseop.A(xclean)
        print('clean: ', xclean.shape)
        print('noisy: ', noisy_y.shape)
        noisy_y = noisy_y + sigma*torch.randn_like(noisy_y)
        scipy.io.savemat('proj.mat', {'proj': noisy_y.cpu().numpy()})

        latents = torch.randn([1, channels, image_size, image_size], device=device)

        sampler_kwargs = {key: value for key, value in sampler_kwargs.items() if value is not None}
        images = dps(net, latents, latents_pos, inverseop, clean=clean, noisy=noisy_y, pad=pad, psize=psize, **sampler_kwargs)


        images = torch.clamp(images, min=0, max=1)
        images = images[:, pad:pad+image_size, pad:pad+image_size]
        images = torch.permute(images, (1,2,0))
        images = images.cpu().numpy()
        cleantmp = np.transpose(clean, (1,2,0))
        thispsnr = psnr(images, cleantmp, data_range=1)
        print('psnr for this image: ', thispsnr)
        myssim = ssim(images, cleantmp, channel_axis=2, data_range=1)
        print('ssim for this image: ', myssim)
        totpsnr += thispsnr
        totssim += myssim
        psnrarr.append(thispsnr)
        ssimarr.append(myssim)

        allclean[loop, :,:,:] = cleantmp
        allrecon[loop,:,:,:] = images

    print('average psnr: ', totpsnr/(len(png_files)))
    print('average ssim: ', totssim/(len(png_files)))

"""


#----------------------------------------------------------------------------

if __name__ == "__main__":
    main()

#----------------------------------------------------------------------------
