import torch
import torch.nn.functional as F
import os
import matplotlib.pyplot as plt

def compute_spectral_maps(data_path, output_path, kernel_size=16):
    """
    Computes sampling probability maps based on local variance (spectral complexity).
    Includes fixes for MRI: Intensity Clipping and Log-Space Variance.
    """
    print(f"Loading data from {data_path}...")
    try:
        data = torch.load(data_path)
    except FileNotFoundError:
        print(f"Error: File not found at {data_path}")
        return

    # Shape: [N, Height, Width] (complex64)
    images = data['x_est'] 
    
    # Take magnitude
    # Shape: [N, 1, H, W]
    images_mag = torch.abs(images).unsqueeze(1) 
    
    print(f"Computing spectral complexity maps for {images.shape[0]} images...")
    
    # --- FIX 2: INTENSITY CLIPPING ---
    # The scalp/fat is very bright. We clip the top 5% of intensities 
    # so the variance calculation isn't dominated by the skull boundary.
    print("Applying intensity clipping (95th percentile)...")
    p95 = torch.quantile(images_mag.view(len(images_mag), -1), 0.90, dim=1)
    # Clamp values to the 95th percentile for each image
    images_mag_clipped = torch.min(images_mag, p95.view(-1, 1, 1, 1))
    
    # We calculate local variance on the CLIPPED image
    padding = kernel_size // 2
    avg_pool = torch.nn.AvgPool2d(kernel_size=kernel_size, stride=1, padding=padding)
    
    mu = avg_pool(images_mag_clipped)
    mu_sq = avg_pool(images_mag_clipped ** 2)
    
    # Compute variance: E[x^2] - (E[x])^2
    sigma_sq = torch.relu(mu_sq - mu ** 2) 
    
    # Handle dimensions if AvgPool changed size slightly
    if sigma_sq.shape[-2:] != images.shape[-2:]:
        sigma_sq = F.interpolate(sigma_sq, size=images.shape[-2:], mode='bilinear')

    # --- FIX 1: LOG-SPACE VARIANCE ---
    # Compresses the dynamic range so internal brain details (low variance)
    # become competitive with edges (high variance).
    sampling_maps = torch.log1p(sigma_sq).squeeze(1)
    
    # --- THRESHOLDING ---
    # Remove pure background noise.
    # We clip the bottom 10% of variance values to 0 to avoid sampling background.
    print("Thresholding background...")
    threshold = torch.quantile(sampling_maps.view(sampling_maps.shape[0], -1), 0.1, dim=1)
    sampling_maps = torch.relu(sampling_maps - threshold.view(-1, 1, 1))
    
    # (Optional) Normalize to sum to 1 per map for probability, 
    # but storing raw scores is often safer/more flexible for the dataloader.
    # The dataloader can handle the normalization.

    print(f"Saving maps to {output_path}...")
    torch.save(sampling_maps, output_path)
    
    # --- VISUALIZATION ---
    print("Generating sanity check visualization...")
    plt.figure(figsize=(15, 5))
    
    # Original
    plt.subplot(1, 3, 1)
    plt.title("Original Image (Mag)")
    plt.imshow(images_mag[5, 0].cpu().numpy(), cmap='gray')
    plt.axis('off')
    
    # Raw Variance (What you had before - mentally visualizing)
    # (Skipping plot to save space, but it was just the skull rings)
    
    # New Log Variance
    plt.subplot(1, 3, 2)
    plt.title("New Sampling Map\n(Clipped + Log Variance)")
    plt.imshow(sampling_maps[5].cpu().numpy(), cmap='inferno')
    plt.axis('off')
    
    # Overlay to check alignment
    plt.subplot(1, 3, 3)
    plt.title("Overlay")
    plt.imshow(images_mag[5, 0].cpu().numpy(), cmap='gray')
    plt.imshow(sampling_maps[5].cpu().numpy(), cmap='inferno', alpha=0.5)
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig("spectral_map_check.png")
    print("Saved visualization to spectral_map_check.png")

if __name__ == "__main__":
    # Settings
    IMSIZE = 384
    # Note: Updated to 2330 based on recommendation, but ensure folder name matches!
    # If your folder is named with 's200', change this back to 200.
    VOLUMES = 2330 
    SLICES = 1
    DB = "32dB"
    
    # Construct path
    # CHECK THIS PATH: Ensure it matches your folder structure on disk.
    # Your creation script used: f"brain_train_d{imsize}_s{max_volumes*num_slices}"
    # So if you generated 2330 slices, folder is likely: brain_train_d384_s2330
    FOLDER_NAME = f"brain_train_d{IMSIZE}_s{VOLUMES*SLICES}" 
    
    # Based on your snippet, your path was:
    BASE_PATH = f"/data2/rohan/brain_train_{IMSIZE}/{DB}"
    # But based on creation script it might be:
    # BASE_PATH = f"/data/datasets/fastmri/{FOLDER_NAME}/{DB}" 
    
    # OVERRIDE: Using the path format from your last snippet:
    BASE_PATH = f"/data2/rohan/brain_train_{IMSIZE}/{DB}"

    INPUT_FILE = os.path.join(BASE_PATH, "noisy.pt")
    OUTPUT_FILE = os.path.join(BASE_PATH, "sampling_maps.pt")
    
    print(f"Looking for data at: {INPUT_FILE}")
    
    if os.path.exists(INPUT_FILE):
        compute_spectral_maps(INPUT_FILE, OUTPUT_FILE)
    else:
        print(f"Could not find file: {INPUT_FILE}")
        print("Please check the BASE_PATH variable in the script.")