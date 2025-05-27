import sys
import os
os.environ['TOOLBOX_PATH'] = '/home/rohan/bart/bart-0.9.00'
sys.path.append('/home/rohan/bart/bart-0.9.00/python')

import argparse
import numpy as np
import h5py
import sigpy as sp
import glob
import random
import matplotlib.pyplot as plt
from tqdm import tqdm as tqdm_base
from bart import bart
import torch

# Fix tqdm multi-instance bug
def tqdm(*args, **kwargs):
    if hasattr(tqdm_base, '_instances'):
        for inst in list(tqdm_base._instances):
            tqdm_base._decr_instances(inst)
    return tqdm_base(*args, **kwargs)

# Constants
center_slice = 2
ACS_size     = 20
H            = 384  # image dimension

# Helper functions

def forward_fs(img, m):
    coil_imgs = img * m
    return bart(1, 'fft -u 3', coil_imgs.transpose(1,2,0)).transpose(2,0,1)


def normalization_const(s, gt):
    """
    Get normalization constant from undersampled RSS
    """
    gt_maps_cropped = sp.resize(s, [s.shape[0], H, H])
    gt_ksp_cropped  = forward_fs(gt[None,...], gt_maps_cropped)
    # zero out everything but ACS
    gt_ksp_acs = sp.resize(
        sp.resize(gt_ksp_cropped, (s.shape[0], ACS_size, ACS_size)),
        gt_ksp_cropped.shape
    )
    ACS_img = sp.rss(
        sp.ifft(gt_ksp_acs, axes=(-2,-1)),
        axes=(0,)
    )
    return np.percentile(np.abs(ACS_img), 99)

# CLI args
parser = argparse.ArgumentParser(description="Generate noisy MRI samples with multiple masks per R-level")
parser.add_argument("--num_seeds",  type=int, default=1,
                    help="Number of different random masks per R-level")
parser.add_argument("--start_seed", type=int, default=0,
                    help="Base seed for reproducible mask generation")
args = parser.parse_args()

# Set top-level random seed and derive mask seeds
random.seed(args.start_seed)
mask_seeds = [random.randint(0, 2**31 - 1) for _ in range(args.num_seeds)]
# R-levels to sample
R_levels = list(range(2, 11))  # 2..10

# Determine noise amplitude based on SNR setting
snr = "32dB"
if   snr == "32dB": noise_amp = np.sqrt(0)
elif snr == "22dB": noise_amp = np.sqrt(10)
elif snr == "12dB": noise_amp = np.sqrt(100)

# Gather k-space files
ksp_files_train = sorted(glob.glob("/data/datasets/fastmri/multicoil_val/*.h5"))
#ksp_files = [f for f in ksp_files_train if 'AXT2' in f]
ksp_files = []

for files in ksp_files_train:
    if 'AXT1' in files or 'FLAIR' in files:
        ksp_files.append(files)
        
print(f"Len ksp files: {len(ksp_files)}")

total_iterations = len(ksp_files)
indexes = [i for i in range(total_iterations)]

# Main loop over all samples
for i in tqdm(range(len(ksp_files))):
    idx = indexes[i]
    fname = os.path.basename(ksp_files[idx])
    if 'AXT1POST' in fname: tag = 't1post'
    elif 'AXT1PRE'  in fname: tag = 't1pre'
    elif 'AXT1'     in fname: tag = 't1'
    elif 'FLAIR'    in fname: tag = 'flair'
    else:                   tag = 'other'
    
    # 1) Load k-space
    with h5py.File(ksp_files[i], 'r') as contents:
        ksp = np.asarray(contents['kspace'][center_slice])
        ksp = ksp.transpose(1,2,0)

    # 2) Coil image via inverse FFT
    cimg = bart(1, 'fft -iu 3', ksp)
    # extract noise region and flatten
    noise   = sp.resize(cimg, [396, cimg.shape[1], cimg.shape[2]])[0:30,0:30]
    noise_flat = noise.reshape(-1, cimg.shape[2])
    # crop image to HxH
    cimg = sp.resize(cimg, [H, H, cimg.shape[2]])

    # 3) Whiten + add white noise
    cimg_white = bart(1, 'whiten', cimg[:,:,None,:], noise_flat[:,None,None,:]).squeeze()
    cimg_white = cimg_white + (noise_amp/np.sqrt(2)) * (
        np.random.normal(size=cimg_white.shape) + 1j*np.random.normal(size=cimg_white.shape)
    )

    # 4) Back to k-space + sensitivity maps
    ksp_white    = bart(1, 'fft -u 3', cimg_white)
    s_maps_white = bart(1, 'ecalib -m 1 -c0', ksp_white[:,:,None,:]).squeeze()

    # 5) Ground-truth recon
    gt_img_white_cropped = sp.resize(
        bart(1,'pics -S -i 30', ksp_white[:,:,None,:], s_maps_white[:,:,None,:]),
        [H, H]
    )

    # Reformat arrays to [coil, H, H]
    ksp_white    = ksp_white.transpose(2,0,1)
    s_maps_white = s_maps_white.transpose(2,0,1)
    cimg_white   = cimg_white.transpose(2,0,1)

    # 6) Compute normalization and renormalize
    norm_const_99_white = normalization_const(s_maps_white, gt_img_white_cropped)
    ksp_white    = ksp_white / norm_const_99_white
    s_maps_white = bart(1,'ecalib -m 1 -c0',
                         ksp_white.transpose(1,2,0)[:,:,None,:]
                       ).squeeze().transpose(2,0,1)

    gt_img_white_cropped = sp.resize(
        bart(1,'pics -S -i 30',
             ksp_white.transpose(1,2,0)[:,:,None,:],
             s_maps_white.transpose(1,2,0)[:,:,None,:]
        ), [H, H]
    )
    cimg_white = bart(1,'fft -iu 3', ksp_white.transpose(1,2,0)).transpose(2,0,1)
    var = np.var(cimg_white[:,0:30,0:30])

    # ——— Build 2D masks [len(R_levels), num_seeds, H, H]
    masks = []
    for R in R_levels:
        lines_total = H
        num_sampled = np.floor(lines_total / R)
        center_idx  = np.arange((lines_total-ACS_size)//2, (lines_total+ACS_size)//2)
        outer_idx   = np.setdiff1d(np.arange(lines_total), center_idx)

        this_R = []
        for seed in mask_seeds:
            np.random.seed(seed)
            choice = np.random.choice(
                outer_idx,
                size=int(num_sampled - ACS_size),
                replace=False
            )
            m = np.zeros((H, H), dtype=float)
            m[:, center_idx] = 1.
            m[:, choice]     = 1.
            this_R.append(m)
        masks.append(np.stack(this_R, axis=0))
    masks_arr = np.stack(masks, axis=0)

    # ——— Print summary
    print(f"\nStep {i} Done")
    print("white SNR:", 10*np.log10(1/var))
    print("gt norm:", np.linalg.norm(gt_img_white_cropped))
    for idx, R in enumerate(R_levels):
        density = (H*H)/masks_arr[idx,0].sum()
        print(f"Mask R={R}: {density:.2f}")

    # ——— Save sample_i.pt and noise_var_i.pt
    out_dir = f"/data/rohan/brain_val_t1_rmask/{snr}/"
    os.makedirs(out_dir, exist_ok=True)
    torch.save({
        'gt':             torch.tensor(gt_img_white_cropped, dtype=torch.complex64),
        'ksp':            torch.tensor(ksp_white,           dtype=torch.complex64),
        's_map':          torch.tensor(s_maps_white,        dtype=torch.complex64),
        'masks':          torch.tensor(masks_arr,           dtype=torch.float32),
        'mask_seeds':     mask_seeds,
        'norm_consts_99': norm_const_99_white,
    }, os.path.join(out_dir, f'sample_{tag}_{i}.pt'))

    torch.save({'noise_var_noisy': var},
               os.path.join(out_dir, f'noise_var_{tag}_{i}.pt'))
