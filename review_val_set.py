#!/usr/bin/env python
"""
This script iterates through a set of sample files,
preprocesses complex-valued ground-truth images by taking their magnitude,
and then saves each image as a separate PNG file to the specified output directory.

Usage:
    python plot_images.py --outdir /path/to/output_dir [--image_size 384]
"""

import os
import pickle
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import tqdm

def plotter(img, filepath):
    """
    Preprocesses and saves an image to a file.

    Args:
        img (torch.Tensor): The image tensor. It may be complex.
        filepath (str): Path to save the PNG file.
    """
    # If the tensor is complex, take the magnitude.
    if torch.is_complex(img):
        img = torch.abs(img)

    # Convert to numpy array and squeeze any unnecessary dimensions.
    arr = img.detach().cpu().numpy()
    if arr.ndim > 2:
        arr = np.squeeze(arr)

    # Plot the image using matplotlib without axes.
    plt.figure()
    plt.imshow(arr, cmap='gray')
    plt.axis('off')
    plt.savefig(filepath, bbox_inches='tight', pad_inches=0)
    plt.close()

def main(image_size, outdir, device):
    # Hardcoded number of files and filepath
    num_files = 266
    data_dir = "/data/datasets/fastmri/brain_val/32dB/"
    
    print(f'Generating images to "{outdir}"...')

    # Loop over the sample files.
    for i in tqdm.tqdm(range(num_files)):
        print(f"\nValidation Sample {i + 1}:")
        
        # Construct the data file path.
        data_file = os.path.join(data_dir, f"sample_{i}.pt")
        
        # Load the sample.
        cont = torch.load(data_file, map_location=device)
        
        # Extract the ground truth image. Expected shape is [1, 1, H, W].
        gt_img = cont['gt'][None, None, ...].to(device)
        
        # Create a unique filename for the saved image.
        out_filename = os.path.join(outdir, f"gt_image_{i:04d}.png")
        plotter(gt_img.squeeze(0), out_filename)
        print(f"Saved ground truth image to {out_filename}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Plot and save all ground-truth images as PNG files."
    )
    parser.add_argument(
        "--outdir", type=str, required=True, 
        help="Directory to save output PNG files."
    )
    parser.add_argument(
        "--image_size", type=int, default=384,
        help="Image size (height/width). Default is 384."
    )
    args = parser.parse_args()

    # Ensure the output directory exists.
    os.makedirs(args.outdir, exist_ok=True)

    # Use GPU if available, otherwise default to CPU.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    main(args.image_size, args.outdir, device)
