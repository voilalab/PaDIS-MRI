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

torch.manual_seed(0)
np.random.seed(0)

def fftmod(x):
    x[...,::2,:] *= -1
    x[...,:,::2] *= -1
    return x

def makeFigures(noisy2, denoised2, orig2, i, imsize=256):
    out_dir = '/home/rohan/ct_data/results_ct_rerun_jan22/'

    # Helper: Convert a tensor with 2 channels (real & imag) to a 2D magnitude image.
    def tensor_to_mag(t):
        print(f"t shape: {t.shape}, {t.dtype}")
        # If t is complex, take its magnitude.
        if torch.is_complex(t):
            t = torch.abs(t)
        # Remove batch dimension if it exists.
        if t.dim() == 4 and t.shape[0] == 1:
            t = t.squeeze(0)  # Now shape becomes [C, H, W]
        # If there's a channel dimension and it has 2 channels, compute magnitude.
        if t.dim() == 3:
            if t.shape[0] == 2:
                # Compute magnitude: sqrt(real^2 + imag^2)
                t = torch.sqrt(t[0]**2 + t[1]**2)
            elif t.shape[0] == 1:
                t = t.squeeze(0)  # Now shape becomes [H, W]
        # If t is already 2D, do nothing.
        return t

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

    plt.savefig(f"{out_dir}{i}_06.png")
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
    # If x0hat is complex, convert it to a two-channel representation.
    if torch.is_complex(x0hat):
        # Converts [B, H, W] to [B, H, W, 2] then permutes to [B, 2, H, W]
        x0hat_ri = torch.view_as_real(x0hat).squeeze(1).permute(0, 3, 1, 2)
    else:
        x0hat_ri = x0hat

    # Crop the spatial dimensions (dimensions 2 and 3) to the unpadded region.
    cropped_x0hat = x0hat_ri[:, :, pad:pad+w, pad:pad+w]
    pred_kspace = inverseop.forward(cropped_x0hat).to(dtype=torch.float32)
    difference = ksp_measured - pred_kspace
    norm = torch.linalg.norm(difference)
    norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]
    return norm_grad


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
    w = len(latents[0, 0, 0, :])
    patches = w // psize + 1
    spaced = np.linspace(0, (patches - 1) * psize, patches, dtype=int)
    x_init = inverseop.adjoint(measurement).detach()
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
    t_steps = (sigma_max ** (1/rho) + step_indices / (num_steps-1) * (sigma_min ** (1/rho) - sigma_max ** (1/rho))) ** rho
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])
    
    # Initialize x by padding the adjoint reconstruction.
    x = sigma_max * torch.randn_like(x_init).cuda()
    x = torch.nn.functional.pad(x_init, (pad, pad, pad, pad), "constant", 0).requires_grad_()
    print(f"x initial shape: {x.shape}")
    for i, (t_cur, t_next) in tqdm.tqdm(enumerate(zip(t_steps[:-1], t_steps[1:]))):
        alpha = 0.5 * t_cur ** 2
        for j in range(10):
            indices = getIndices(spaced, patches, pad, psize)
            # Convert current x (shape [B,1,H,W]) to two-channel real [B,2,H,W]
            x_ri = torch.view_as_real(x.squeeze(1)).permute(0, 3, 1, 2)
            # print(f"input to network: {x_ri.shape}, dtype: {x_ri.dtype}")
            D_ri = denoisedFromPatches(net, x_ri, t_cur, latents_pos, None, indices, t_goal=0, wrong=False)
            # print(f"output from network: {D_ri.shape}")
            
            # Merge the two channels back into a complex tensor.
            D = torch.complex(D_ri[:, 0], D_ri[:, 1])  # Shape: [B, H, W]
            D = D.unsqueeze(1)  # Now shape: [B, 1, H, W]
            # print(f"D after merging channels: {D.shape}, dtype: {D.dtype}, x shape: {x.shape}")
            score = (D - x) / t_cur ** 2
            z = randn_like(x)
            
            # Use the network output directly as x0hat.
            x0hat = D
            norm_grad = measurement_cond_fn(measurement, x, x0hat, inverseop, pad=pad, w=w)
            x = x - zeta * norm_grad
            
            print("zeta: ", zeta)
            print("norm_grad", np.linalg.norm(norm_grad.cpu().flatten()))
            print("x", np.linalg.norm(x.cpu().detach().numpy().flatten()))
            # print(f"rmse: {np.linalg.norm(clean.cpu().numpy() - x.cpu().detach().numpy())/np.linalg.norm(clean.cpu().numpy())}")
            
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
x_next = x_hat + h * d_cur - (l_ss / torch.sqrt(sse_ind)[:,None,None,None]) * likelihood_score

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
        
    
    num_files = 266
    filepath = "/data/datasets/fastmri/brain_val/32dB/"
    mask_select = 3
    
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
    
    for i in tqdm.tqdm(range(num_files)):
        print("\nValidation Sample " + str(i+1) + ":\n")
        data_file = filepath + f"sample_{i}.pt"
        cont = torch.load(data_file)
        
        gt_img = cont['gt'][None,None,...].cuda() #shape: [1, 1, 384, 384]
        plotter(gt_img.cpu().squeeze(0), "gt_image_temp")
        s_maps = fftmod(cont['s_map'])[None,...].cuda()
        fs_ksp = fftmod(cont['ksp'])[None,...].cuda()
        mask_str = f"mask_{mask_select}"
        mask = cont[mask_str][None,...].cuda()
        ksp = mask * fs_ksp
        
        mri_inf_utils = MRI_utils(maps=s_maps, mask=mask)
        
        
        
        # adj_img = mri_inf_utils.adjoint(ksp) # is adj_img or gt the clean image? #
        # gt_real_channels = torch.view_as_real(gt_img.squeeze(1)).permute(0, 3, 1, 2)  # Shape: [B, 2, H, W]
        # print(f"gt_real_channels: {gt_real_channels.shape}")
        # real_image = mri_inf_utils.adjoint(fs_ksp)
        # print(f"diff gt, adj: {torch.linalg.norm(gt_img - real_image)}")
        # print(f"real_image shape: {real_image.shape}")
        # forward_mri = mri_inf_utils.forward(gt_real_channels)
        # adj_mri = mri_inf_utils.adjoint(forward_mri)
        # print(f"forward shape: {forward_mri.shape}, adjoint shape: {real_image.shape}")
        # print(f"diff: {torch.linalg.norm(adj_mri-gt_img)}")
        
        # plotter(real_image.squeeze(0), "fs_ksp_temp")
        
        
        
        print("gt_img ", gt_img.shape)
        print("s_maps ", s_maps.shape)
        print("fs_ksp ", fs_ksp.shape)
        print("mask ", mask.shape)
        # print("adj_imag ", adj_img.shape) 
        
               # DIAGNOSTIC TEST 1: Check if forward and adjoint are mathematical adjoints
        # print("\n===== DIAGNOSTIC TEST 1: ADJOINT TEST =====")
        # print("Testing if forward and adjoint operators are mathematical adjoints...")
        # adjoint_test_passed = adjoint_test(mri_inf_utils)
        # print(f"Adjoint test passed: {adjoint_test_passed}")
        
        # # DIAGNOSTIC TEST 2: Sanity check - forward then adjoint
        # print("\n===== DIAGNOSTIC TEST 2: OPERATOR SANITY CHECK =====")
        # print("Testing forward->adjoint reconstruction quality...")
        # sanity_rmse = operator_sanity_check(mri_inf_utils, gt_img)
        # print(f"Sanity check RMSE: {sanity_rmse}")
        
        # # MAIN DIAGNOSTIC TEST: Test operators without masking
        # no_mask_rmse = test_no_mask_operators(s_maps, gt_img)
        # print(f"No mask rmse: {no_mask_rmse}")
        no_mask_utils = MRI_utils_no_mask(maps=s_maps)
        # learning_rates = [0.01, 0.05, 0.1]
        
        # for lr in learning_rates:
        #     # Test function to optimize image to match fully sampled k-space
        #     print(f"\nOptimizing with learning rate = {lr}")
            
        #     # Start with the adjoint of fs_ksp
                        
        #     # Start with the adjoint of fs_ksp
        #     x_init = no_mask_utils.adjoint(fs_ksp).detach()
        #     # Add noise to create a non-perfect starting point
        #     noise_factor = 0.3
        #     noisy_x = x_init + noise_factor * torch.randn_like(x_init)
        #     x = noisy_x.clone().requires_grad_(True)
            
        #     # Initialize metrics tracking
        #     data_rmses = []
        #     image_rmses = []
            
        #     # Optimization loop
        #     num_steps = 50
        #     for step in range(num_steps):
        #         # Forward projection to k-space
        #         x_realimag = torch.view_as_real(x.squeeze(1)).permute(0, 3, 1, 2)
        #         pred_kspace = no_mask_utils.forward(x_realimag)
                
        #         # Compute loss
        #         loss = torch.sum(torch.abs(fs_ksp - pred_kspace)**2)
                
        #         # Compute gradient
        #         grad = torch.autograd.grad(loss, x, create_graph=False)[0]
                
        #         # Update x with gradient descent
        #         with torch.no_grad():
        #             x = x - lr * grad
                    
        #             # Calculate and print current errors
        #             if step % 10 == 0:
        #                 x_realimag = torch.view_as_real(x.squeeze(1)).permute(0, 3, 1, 2)
        #                 pred_kspace = no_mask_utils.forward(x_realimag)
                        
        #                 data_rmse = torch.norm(fs_ksp - pred_kspace) / torch.norm(fs_ksp)
        #                 image_rmse = torch.norm(x - gt_img) / torch.norm(gt_img)
                        
        #                 data_rmses.append(data_rmse.item())
        #                 image_rmses.append(image_rmse.item())
                        
        #                 print(f"Step {step}: Data RMSE = {data_rmse.item():.6f}, Image RMSE = {image_rmse.item():.6f}")
                        
        #                 # Visualize every 20 steps
        #                 if step % 20 == 0:
        #                     plotter(x.detach(), f"optimization_no_mask_lr{lr}_step{step}")
                
        #         # Re-enable gradients for next iteration
        #         x = x.detach().requires_grad_(True)
            
        #     # Display final reconstruction
        #     final_rmse = torch.norm(x - gt_img) / torch.norm(gt_img)
        #     print(f"Final RMSE with learning rate {lr}: {final_rmse.item():.6f}")
        #     plotter(x.detach(), f"final_no_mask_lr{lr}")
            
        #     # Plot convergence
        #     try:
        #         plt.figure(figsize=(10, 5))
        #         plt.plot(range(0, num_steps, 10), data_rmses, label='Data RMSE')
        #         plt.plot(range(0, num_steps, 10), image_rmses, label='Image RMSE')
        #         plt.xlabel('Iteration')
        #         plt.ylabel('RMSE')
        #         plt.title(f'Convergence with LR={lr}')
        #         plt.legend()
        #         plt.savefig(f'/home/rohan/ct_data/results_ct_rerun_jan22/convergence_lr{lr}.png')
        #         plt.close()
        #     except Exception as e:
        #         print(f"Error plotting convergence: {e}")
        
        latents = torch.randn([1, channels, image_size, image_size], device=device)
        sampler_kwargs = {key: value for key, value in sampler_kwargs.items() if value is not None}
        print(f"pad: {pad}, psize: {psize}")
        images = dps(net, latents, latents_pos, mri_inf_utils, clean=gt_img, measurement=ksp, pad=pad, psize=psize, **sampler_kwargs)
        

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
