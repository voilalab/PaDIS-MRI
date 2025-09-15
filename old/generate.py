import os
import re
import click
import tqdm
import pickle
import numpy as np
import torch
import torch.nn.functional as F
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
import torchvision.utils as vutils
from inverse_operators import *  # assumes MRI_utils and InverseOperator are defined here
from denoise_padding import denoisedFromPatches, getIndices, denoisedOverlap, denoisedTile

torch.manual_seed(123)
np.random.seed(123)

def clamp_complex_magnitude(x, min_mag=0.0, max_mag=1.0):
    """
    Clamps the magnitude of a complex tensor x into the range [min_mag, max_mag],
    preserving its phase (angle). 
    """
    mag = x.abs()
    phase = x / (mag + 1e-8)
    mag_clamped = torch.clamp(mag, min_mag, max_mag)
    return mag_clamped * phase

def fftmod(x):
    x[..., ::2, :] *= -1
    x[..., :, ::2] *= -1
    return x

def makeFigures(noisy2, denoised2, orig2, i, imsize=256):
    out_dir = '/home/rohan/ct_data/results_ct_rerun_jan22/'

    noisy_mag = torch.abs(noisy2.squeeze(0))
    denoised_mag = torch.abs(denoised2.squeeze(0))
    orig_mag = torch.abs(orig2.squeeze(0))
    
    plt.imshow(denoised_mag.cpu().numpy())
    plt.savefig(f"{out_dir}_temp.png")

    noisy_np = np.clip(noisy_mag.cpu().numpy(), 0, 1)
    denoised_np = np.clip(denoised_mag.cpu().numpy(), 0, 1)
    orig_np = np.clip(orig_mag.cpu().numpy(), 0, 1)

    noisypsnr = psnr(noisy_np, orig_np, data_range=1)
    denoisedpsnr = psnr(denoised_np, orig_np, data_range=1)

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

    plt.savefig(f"{out_dir}{i}_011_uncond_p32.png")
    plt.show()
    plt.close('all')

def plotter(img, name):
    """
    Plot and save a complex image.
    Handles various input shapes and ensures proper conversion.
    """
    outdir = '/home/rohan/ct_data/results_ct_rerun_jan22/'
    
    if torch.is_complex(img):
        img = torch.abs(img)
    
    img_np = img.detach().cpu().numpy()
    while img_np.ndim > 2:
        img_np = np.squeeze(img_np, axis=0)
    
    if img_np.ndim == 3:
        img_np = img_np[0]
    
    if img_np.ndim != 2:
        raise ValueError(f"Failed to convert tensor to 2D array. Current shape: {img_np.shape}")
    
    plt.figure(figsize=(8, 8))
    plt.imshow(img_np, cmap='gray')
    plt.colorbar()
    plt.title(name)
    plt.savefig(f"{outdir}_{name}.png")
    plt.close()

def getIndices(spaced, patches, pad, psize, freezeindex=False):
    a, b = 0, 0
    if pad > 0:
        a = random.randint(0, pad - 1)
        b = random.randint(0, pad - 1)
    if freezeindex:
        a = 0
        b = 0
    indices = []
    for p in range(patches):
        for q in range(patches):
            indices.append([spaced[p] + a, spaced[p] + a + psize,
                            spaced[q] + b, spaced[q] + b + psize])
    return indices

def denoisedFromPatches(net, x, t_hat, latents_pos, class_labels, indices, t_goal=-1, avg=1, spaced=[], wrong=False):
    if len(spaced) > 1:
        indices = getIndices(spaced, 5, 24, 56)
    x_hat = x.clone() if not wrong else x
        
    B, channels, N, _ = x_hat.shape
    psize = indices[0][1] - indices[0][0]
    num_patches = len(indices)
    pad = int((N - np.sqrt(num_patches) * psize))
    
    output = torch.zeros_like(x_hat)
    x_input = torch.zeros(B * num_patches, channels, psize, psize, device=x_hat.device, dtype=x_hat.dtype)
    pos_input = torch.zeros(B * num_patches, 2, psize, psize, device=latents_pos.device, dtype=latents_pos.dtype)

    for b in range(B):
        for i, z in enumerate(indices):
            x_input[b * num_patches + i] = x_hat[b, :, z[0]:z[1], z[2]:z[3]].squeeze(0)
            pos_input[b * num_patches + i] = latents_pos[b, :, z[0]:z[1], z[2]:z[3]].squeeze(0)  
        
    bigout = net(x_input, t_hat, pos_input, class_labels).to(torch.float64)
    
    for b in range(B):
        for i, z in enumerate(indices):
            x_patch = x_hat[b, :, z[0]:z[1], z[2]:z[3]]
            output[b, :, z[0]:z[1], z[2]:z[3]] += bigout[b * num_patches + i]
            output[b, :, z[0]:z[1], z[2]:z[3]] -= x_patch
        
    x_hat = x_hat + output

    temp = t_goal + torch.randn_like(x_hat) * t_goal
    temp[:, :, pad:N - pad, pad:N - pad] = x_hat[:, :, pad:N - pad, pad:N - pad]
    return temp

@torch.no_grad()
def dps_uncond(
    net,
    batch_size=1,
    resolution=384,
    psize=96,
    pad=96,  # Use padding if your training used it
    num_steps=50,
    sigma_min=0.003,
    sigma_max=10,
    rho=7,
    device='cuda',
    randn_like=torch.randn_like,
):
    """
    Unconditional generation with patch-based denoising.
    """
    net.eval()

    shape = (batch_size, 1, resolution, resolution)
    x_init = torch.zeros(shape, dtype=torch.complex64, device=device)
    x = sigma_max * randn_like(x_init)
    
    if pad > 0:
        x = F.pad(x, (pad, pad, pad, pad), 'constant', 0)

    step_indices = torch.arange(num_steps, dtype=torch.float64, device=device)
    t_steps = (sigma_max ** (1 / rho) + (step_indices / (num_steps - 1)) *
               (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

    patches = (resolution // psize) + 1
    spaced = np.linspace(0, (patches - 1) * psize, patches, dtype=int)
    
    x_start = 0
    y_start = 0
    resolution_with_pad = resolution + 2 * pad
    x_pos = torch.arange(x_start, x_start + resolution_with_pad).view(1, -1).repeat(resolution_with_pad, 1)
    y_pos = torch.arange(y_start, y_start + resolution_with_pad).view(-1, 1).repeat(1, resolution_with_pad)
    x_pos = (x_pos / (resolution_with_pad - 1) - 0.5) * 2.
    y_pos = (y_pos / (resolution_with_pad - 1) - 0.5) * 2.
    latents_pos = torch.stack([x_pos, y_pos], dim=0).to(device)
    latents_pos = latents_pos.unsqueeze(0).repeat(batch_size, 1, 1, 1)
    
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        print(f"iter: {i}")
        alpha = 0.5 * t_cur ** 2
        
        for j in range(2):
            indices = getIndices(spaced, patches, pad, psize)
            x_ri = torch.view_as_real(x.squeeze(1)).permute(0, 3, 1, 2)
            D_ri = denoisedFromPatches(net, x_ri, t_cur, latents_pos, None, indices, t_goal=0, wrong=False)
            D = torch.complex(D_ri[:, 0], D_ri[:, 1])
            D = D.unsqueeze(1)
            score = (D - x) / (t_cur ** 2)
            z = randn_like(x)
            if i < num_steps - 1:
                x = x + alpha / 2 * score + torch.sqrt(alpha) * z
            else:
                x = x + alpha / 2 * score
    if pad > 0:
        x = x[:, :, pad:-pad, pad:-pad]

    return x.detach()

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

def parse_int_list(s):
    if isinstance(s, list):
        return s
    ranges = []
    range_re = re.compile(r'^(\d+)-(\d+)$')
    for p in s.split(','):
        m = range_re.match(p)
        if m:
            ranges.extend(range(int(m.group(1)), int(m.group(2)) + 1))
        else:
            ranges.append(int(p))
    return ranges

def set_requires_grad(model, value):
    for param in model.parameters():
        param.requires_grad = value

#----------------------------------------------------------------------------
# Main command-line interface

@click.command()
@click.option('--network', 'network_pkl', help='Network pickle filename', metavar='PATH|URL', type=str, required=True)
@click.option('--outdir', help='Where to save the output images', metavar='DIR', type=str, required=True)
@click.option('--image_size', help='Sample resolution', metavar='INT', type=int, default=384)
@click.option('--pad', help='Pad width', metavar='INT', type=int, default=96)
@click.option('--psize', help='Patch size', metavar='INT', type=int, default=96)
@click.option('--blursize', help='Size of blur kernel', metavar='INT', type=click.IntRange(min=1), default=31, show_default=True)
@click.option('--channels', help='Image channels', metavar='INT', type=click.IntRange(min=1), default=1, show_default=True)
@click.option('--sigma', help='Noise of measurement', metavar='FLOAT', type=click.FloatRange(min=0), default=0, show_default=True)
@click.option('--scale', help='Superresolution scale', metavar='INT', type=click.IntRange(min=1), default=2, show_default=True)
@click.option('--class', 'class_idx', help='Class label  [default: random]', metavar='INT', type=click.IntRange(min=0), default=None)
@click.option('--steps', 'num_steps', help='Number of sampling steps', metavar='INT', type=click.IntRange(min=1), default=18, show_default=True)
@click.option('--sigma_min', help='Lowest noise level', metavar='FLOAT', type=click.FloatRange(min=0, min_open=True))
@click.option('--sigma_max', help='Highest noise level', metavar='FLOAT', type=click.FloatRange(min=0, min_open=True))
@click.option('--rho', help='Time step exponent', metavar='FLOAT', type=click.FloatRange(min=0, min_open=True), default=7, show_default=True)
@click.option('--S_churn', 'S_churn', help='Stochasticity strength', metavar='FLOAT', type=click.FloatRange(min=0), default=0, show_default=True)
@click.option('--S_min', 'S_min', help='Stoch. min noise level', metavar='FLOAT', type=click.FloatRange(min=0), default=0, show_default=True)
@click.option('--S_max', 'S_max', help='Stoch. max noise level', metavar='FLOAT', type=click.FloatRange(min=0), default='inf', show_default=True)
@click.option('--S_noise', 'S_noise', help='Stoch. noise inflation', metavar='FLOAT', type=float, default=1, show_default=True)
@click.option('--zeta', help='Step size', metavar='FLOAT', type=click.FloatRange(min=0), default=1.0, show_default=True)
@click.option('--solver', help='Ablate ODE solver', metavar='euler|heun', type=click.Choice(['euler', 'heun']))
@click.option('--disc', 'discretization', help='Time step discretization', metavar='vp|ve|iddpm|edm', type=click.Choice(['vp', 've', 'iddpm', 'edm']))
@click.option('--schedule', help='Noise schedule sigma(t)', metavar='vp|ve|linear', type=click.Choice(['vp', 've', 'linear']))
@click.option('--scaling', help='Signal scaling s(t)', metavar='vp|none', type=click.Choice(['vp', 'none']))
def main(network_pkl, image_size, outdir, blursize, scale, channels, sigma, pad, psize,
         device=torch.device('cuda'), **sampler_kwargs):
    print(f'Loading network from "{network_pkl}"...')
    with dnnlib.util.open_url(network_pkl, verbose=False) as f:
        net = pickle.load(f)['ema'].to(device)
        
        
    # Generate a batch of 4 unconditional samples.
    samples_cplx = dps_uncond(
        net=net,
        batch_size=4,
        resolution=image_size,
        psize=psize,
        pad=pad,
        num_steps=65,
        sigma_min=0.003,
        sigma_max=10,
        rho=7,
        device=device,
    )
            
    samples_cpu = samples_cplx.cpu()
    
    # Create a grid of images.
    # Here we convert the complex samples to magnitude images.
    mags = torch.clamp(torch.abs(samples_cpu), min=0, max=1)
    grid = vutils.make_grid(mags, nrow=2, padding=2, normalize=True)
    plt.figure(figsize=(8, 8))
    plt.imshow(grid.permute(1, 2, 0).cpu().numpy(), cmap='gray')
    plt.axis('off')
    plt.title("Generated Samples Grid")
    grid_path = os.path.join(outdir, f"grid_sample_002472_65.png")
    plt.savefig(grid_path)
    plt.show()
    plt.close()

if __name__ == "__main__":
    main()
