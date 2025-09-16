
"""Main training loop."""

import os
import sys
import time
import copy
import json
import pickle
import psutil
import numpy as np
import torch
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
import dnnlib
from torch_utils import distributed as dist
from torch_utils import training_stats
from torch_utils import misc
import torchvision.utils as vutils
import wandb

from training.patch_loss import Patch_EDMLoss
from diffusers import AutoencoderKL

# sys.path.append('/home/rohan/PaDIS')
# from denoise_padding import denoisedFromPatches, getIndices

sys.path.append('/home/rohan/PaDIS/training')
from dataset import ImageFolderDataset2, ImageFolderDataset3, ImageFolderDataset5, ImageFolderDatasetX

def set_requires_grad(model, value):
    for param in model.parameters():
        param.requires_grad = value
        
        
import torch
import torch.nn.functional as F
import numpy as np
import tqdm
import random


def getIndices(spaced, patches, pad, psize, freezeindex = False):
    a, b = 0, 0  # Default values when pad = 0
    if pad > 0:
        a = random.randint(0, pad-1)
        b = random.randint(0, pad-1)
    if freezeindex:
        a = 0
        b = 0
    indices = []
    for p in range(patches):
        for q in range(patches):
            indices.append([spaced[p]+a, spaced[p]+a+psize, spaced[q]+b, spaced[q]+b+psize])
    return indices

def denoisedFromPatches(net, x, t_hat, latents_pos, class_labels, indices, t_goal = -1, avg=1, spaced=[], wrong=False):
    if len(spaced) > 1:
        indices = getIndices(spaced, 5, 24, 56)
    if wrong:
        x_hat = x
    else:
        x_hat = torch.clone(x)
    channels = len(x_hat[0,:,0,0])
    N = len(x_hat[0,0,0,:])
    psize = indices[0][1] - indices[0][0]
    patches = len(indices)
    pad = int((N - np.sqrt(patches)*psize))

    output = torch.zeros_like(x_hat)
    x_input = torch.zeros(patches, channels, psize, psize).to(torch.device('cuda'))
    pos_input = torch.zeros(patches, 2, psize, psize).to(torch.device('cuda'))

    for i in range(patches):
        z = indices[i]
        x_input[i,:,:,:] = torch.squeeze(x_hat[0,:,z[0]:z[1], z[2]:z[3]])
        pos_input[i,:,:,:] = torch.squeeze(latents_pos[:,:,z[0]:z[1], z[2]:z[3]])
    bigout = net(x_input, t_hat, pos_input, class_labels).to(torch.float64)

    for i in range(patches):
        z = indices[i]
        x_patch = x_hat[0,:,z[0]:z[1], z[2]:z[3]]
        output[0,:,z[0]:z[1], z[2]:z[3]] += bigout[i,:,:,:]
        output[0,:,z[0]:z[1], z[2]:z[3]] -= x_patch
    x_hat = x_hat + output

    temp = t_goal + torch.randn_like(x_hat) * t_goal
    temp[:,:,pad:N-pad, pad:N-pad] = x_hat[:,:,pad:N-pad, pad:N-pad]
    return temp

@torch.no_grad()
def dps_uncond(
    net,
    batch_size=1,
    resolution=384,
    psize=96,  # was 96
    pad=96,     # was 96             # If you trained with padding, keep it; otherwise 0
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
    was_training = net.training
    net.eval()

    shape = (batch_size, 1, resolution, resolution)

    x_init = torch.zeros(shape, dtype=torch.complex64, device=device)  # or you can skip x_init entirely
    
    if callable(randn_like):
        x = sigma_max * randn_like(x_init)
    else:
        x = sigma_max * torch.randn_like(x_init)
    
    # latents = torch.randn([batch_size, 1, resolution, resolution], device=device)
    # If you do zero padding:
    if pad > 0:
        x = F.pad(x, (pad, pad, pad, pad), 'constant', 0)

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
        alpha = 0.5 * t_cur ** 2
        
        for j in range(2):
            indices = getIndices(spaced, patches, pad, psize)  # presumably your own function

            x_ri = torch.view_as_real(x.squeeze(1)).permute(0, 3, 1, 2)  # Original logic
            D_ri = denoisedFromPatches(net, x_ri, t_cur, latents_pos, None,  
                                       indices, t_goal=0, wrong=False)

            # Merge back to complex if needed:
            D = torch.complex(D_ri[:, 0], D_ri[:, 1])  # shape [B,H,W]
            D = D.unsqueeze(1)  # shape [B,1,H,W]
            score = (D - x) / (t_cur ** 2)
            z = randn_like(x)

            if i < num_steps - 1:
                x = x + alpha/2 * score + torch.sqrt(alpha) * z
            else:
                x = x + alpha/2 * score
    if pad > 0:
        x = x[:, :, pad:-pad, pad:-pad]

    net.train(was_training)
    return x.detach()

def generate_uncond_grid(net, seeds, device, num_steps=65, resolution=384, psize=96, pad=96):
    """
    Generates a grid of unconditional samples from multiple seeds.
    Returns a single image (as a CHW tensor) that you can log or save.
    """
    net.eval()
    sample_list = []
    for seed in seeds:
        gen = torch.Generator(device=device).manual_seed(seed)

        # Generate one unconditional sample:
        sample_cplx = dps_uncond(
            net=net,
            batch_size=1,
            resolution=resolution,
            psize=psize,
            pad=pad,
            num_steps=num_steps,
            sigma_min=0.003,
            sigma_max=10,
            rho=7,
            device=device,
            randn_like=lambda t: torch.randn_like(t, generator=gen)
        )  # shape [1, 1, H, W] (complex)

        # Convert to magnitude:
        mag = torch.abs(sample_cplx.squeeze(0)).cpu()  # [1, H, W]
        sample_list.append(mag)  # store [1, H, W] float

    # Stack them along batch dimension: shape [N, 1, H, W]
    all_samples = torch.stack(sample_list, dim=0)

    # Optionally normalize or clamp to [0,1]:
    all_samples = torch.clamp(all_samples, 0, 1)
    grid = vutils.make_grid(all_samples, nrow=4, padding=2, normalize=False)

    return grid


#----------------------------------------------------------------------------

def training_loop(
    run_dir             = '.',      # Output directory.
    dataset_kwargs      = {},       # Options for training set.
    data_loader_kwargs  = {},       # Options for torch.utils.data.DataLoader.
    network_kwargs      = {},       # Options for model and preconditioning.
    loss_kwargs         = {},       # Options for loss function.
    optimizer_kwargs    = {},       # Options for optimizer.
    augment_kwargs      = None,     # Options for augmentation pipeline, None = disable.
    seed                = 0,        # Global random seed.
    batch_size          = 512,      # Total batch size for one training iteration.
    batch_gpu           = None,     # Limit batch size per GPU, None = no limit.
    total_kimg          = 200000,   # Training duration, measured in thousands of training images.
    ema_halflife_kimg   = 500,      # Half-life of the exponential moving average (EMA) of model weights.
    ema_rampup_ratio    = 0.05,     # EMA ramp-up coefficient, None = no rampup.
    lr_rampup_kimg      = 10000,    # Learning rate ramp-up duration.
    loss_scaling        = 1,        # Loss scaling factor for reducing FP16 under/overflows.
    kimg_per_tick       = 50,       # Interval of progress prints.
    snapshot_ticks      = 50,       # How often to save network snapshots, None = disable.
    state_dump_ticks    = 500,      # How often to dump training state, None = disable.
    resume_pkl          = None,     # Start from the given network snapshot, None = random initialization.
    resume_state_dump   = None,     # Start from the given training state, None = reset training state.
    resume_kimg         = 0,        # Start from the given training progress.
    cudnn_benchmark     = True,     # Enable torch.backends.cudnn.benchmark?
    real_p              = 0.5,      # Probability of using the largest patch size
    train_on_latents    = False,    # Always keep as false
    progressive         = False,
    padding             = 0,        # Whether to use zero padding
    pad_width           = 0,       # Width of zero padding on each side
    device              = torch.device('cuda'),
    four_channels = 1,              # Always keep as 1
    hash_channels = 1,              # Always keep as 1
):
    start_time = time.time()
    np.random.seed((seed * dist.get_world_size() + dist.get_rank()) % (1 << 31))
    torch.manual_seed(np.random.randint(1 << 31))
    torch.backends.cudnn.benchmark = cudnn_benchmark
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    
    if dist.get_rank() == 0:  ### NEW
        wandb.init(
            project="PaDIS-MRI",
            config={
                "total_kimg": total_kimg
            },
        )

    # Select batch size per GPU.
    batch_gpu_total = batch_size // dist.get_world_size()
    if batch_gpu is None or batch_gpu > batch_gpu_total:
        batch_gpu = batch_gpu_total
    num_accumulation_rounds = batch_gpu_total // batch_gpu
    assert batch_size == batch_gpu * num_accumulation_rounds * dist.get_world_size()

    # Load dataset.
    dist.print0('Loading dataset...')
    #dataset_obj = dnnlib.util.construct_class_by_name(**dataset_kwargs) # subclass of training.dataset.Dataset
    # mypath = '/home/rohan/PaDIS/training/processed_images.mat'
    # mypath = '/home/rohan/mri/x_est_gt_processed_images.mat'
    
    
    # mypath = '/data/datasets/fastmri/brain_train_384/32dB/noisy.pt'
    mypath = '/data/datasets/fastmri/brain_train_t2_d384_s500/32dB/noisy.pt'
    
    #this should contain a mat file with a variable called 'images' of size 256x256xH where H is the number of training images
    imsize = 384
    dataset_obj = ImageFolderDatasetX(mypath, imsize + 2*pad_width, pad=pad_width, channels=2, imsize=imsize)

    # dataset_obj = ImageFolderDataset3(mypath, imsize + 2*pad_width, pad=pad_width, bigdata=False, channels=1, imsize=imsize, zlast=True)
    # dataset_obj = ImageFolderDataset5(mypath, 256 + 2*pad_width, pad=pad_width, channels=1, cache=False)

    dataset_sampler = misc.InfiniteSampler(dataset=dataset_obj, rank=dist.get_rank(), num_replicas=dist.get_world_size(), seed=seed)
    dataset_iterator = iter(torch.utils.data.DataLoader(dataset=dataset_obj, sampler=dataset_sampler, batch_size=batch_gpu, **data_loader_kwargs))

    img_resolution, img_channels = dataset_obj.resolution, dataset_obj.num_channels

    if train_on_latents:
        img_vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").to(device)
        img_vae.eval()
        set_requires_grad(img_vae, False)
        latent_scale_factor = 0.18215
        img_resolution, img_channels = dataset_obj.resolution // 8, 4
    else:
        img_vae = None

    # Construct network.
    dist.print0('Constructing network...')
    if not four_channels==1:
        # print("Four channels")
        net_input_channels = img_channels + 2*four_channels
    elif not hash_channels==1:
        # print("Hash channels")
        net_input_channels = img_channels + hash_channels
    else:
        # print("Else")
        net_input_channels = img_channels + 2 # this accounts for positional encodings, which are concatenated in channel dimension.
    # print(f"net_input_channels: {net_input_channels}") 
    # print(f"out_channels: {4 if train_on_latents else dataset_obj.num_channels}")
    
    interface_kwargs = dict(img_resolution=img_resolution,
                            img_channels=net_input_channels,
                            out_channels=4 if train_on_latents else dataset_obj.num_channels,
                            label_dim=dataset_obj.label_dim)
    print(network_kwargs)
    print(interface_kwargs)
    net = dnnlib.util.construct_class_by_name(**network_kwargs, **interface_kwargs) # subclass of torch.nn.Module

    # network_pkl = '/n/badwater/z/jashu/Patch-Diffusion/training-runs/188phantoms2d/network-snapshot-000500.pkl'
    # with dnnlib.util.open_url(network_pkl, verbose=False) as f:
    #     net = pickle.load(f)['ema'].to(device)
    # print('Loaded checkpoint from ', network_pkl)
    net.train().requires_grad_(True).to(device)

    if dist.get_rank() == 0:
        with torch.no_grad():
            images = torch.zeros([batch_gpu, img_channels, net.img_resolution, net.img_resolution], device=device)
            sigma = torch.ones([batch_gpu], device=device)
            x_pos = torch.zeros([batch_gpu, 2, net.img_resolution, net.img_resolution], device=device)
            labels = torch.zeros([batch_gpu, net.label_dim], device=device)
            print(f"Shape of images: {images[:,:,pad_width:imsize+pad_width, pad_width:imsize+pad_width].shape}")  # Should be [batch_size, 2, 384, 384]
            # print(f"Shape of x_pos: {x_pos[:,:,pad_width:imsize+pad_width, pad_width:imsize+pad_width].shape}")

            misc.print_module_summary(net, [images[:,:,pad_width:imsize+pad_width, pad_width:imsize+pad_width], sigma, x_pos[:,:,pad_width:imsize+pad_width, pad_width:imsize+pad_width], labels], max_nesting=2)

    # Setup optimizer.
    dist.print0('Setting up optimizer...')
    loss_fn = dnnlib.util.construct_class_by_name(**loss_kwargs) # training.loss.(VP|VE|EDM)Loss
    optimizer = dnnlib.util.construct_class_by_name(params=net.parameters(), **optimizer_kwargs) # subclass of torch.optim.Optimizer
    augment_pipe = dnnlib.util.construct_class_by_name(**augment_kwargs) if augment_kwargs is not None else None # training.augment.AugmentPipe
    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[device], broadcast_buffers=False)
    ema = copy.deepcopy(net).eval().requires_grad_(False)

    # Resume training from previous snapshot.
    if resume_pkl is not None:
        dist.print0(f'Loading network weights from "{resume_pkl}"...')
        if dist.get_rank() != 0:
            torch.distributed.barrier() # rank 0 goes first
        with dnnlib.util.open_url(resume_pkl, verbose=(dist.get_rank() == 0)) as f:
            data = pickle.load(f)
        if dist.get_rank() == 0:
            torch.distributed.barrier() # other ranks follow
        misc.copy_params_and_buffers(src_module=data['ema'], dst_module=net, require_all=False)
        misc.copy_params_and_buffers(src_module=data['ema'], dst_module=ema, require_all=False)
        del data # conserve memory
    if resume_state_dump:
        dist.print0(f'Loading training state from "{resume_state_dump}"...')
        data = torch.load(resume_state_dump, map_location=torch.device('cpu'))
        misc.copy_params_and_buffers(src_module=data['net'], dst_module=net, require_all=True)
        optimizer.load_state_dict(data['optimizer_state'])
        del data # conserve memory

    # Train.
    dist.print0(f'Training for {total_kimg} kimg...')
    dist.print0()
    cur_nimg = resume_kimg * 1000
    cur_tick = 0
    tick_start_nimg = cur_nimg
    tick_start_time = time.time()
    maintenance_time = tick_start_time - start_time
    dist.update_progress(cur_nimg // 1000, total_kimg)
    stats_jsonl = None
    batch_mul_dict = {512: 1, 256: 1, 128: 4, 96: 8, 64: 16, 56: 16, 48: 16, 32: 32, 24: 32, 16: 64}
    # added for full image: 
    if padding == 0: batch_mul_dict[img_resolution] = 1
    if train_on_latents:
        p_list = np.array([(1 - real_p), real_p])
        patch_list = np.array([img_resolution // 2, img_resolution])
        batch_mul_avg = np.sum(p_list * np.array([2, 1]))
    else:
        p_list = np.array([(1-real_p)*2/5, (1-real_p)*3/5, real_p])
        if padding:
            patch_list = np.array([16, 32, 64])
        else:
            # full image only
            # print("THIS SHOULD NEVER RUN")
            # patch_list = np.array([img_resolution//4, img_resolution//2, img_resolution])
            patch_list = np.array([img_resolution])
            p_list     = np.array([1.0])
            
        batch_mul_avg = np.sum(np.array(p_list) * np.array([4, 2, 1]))  # 2
    while True:

        # Accumulate gradients.
        optimizer.zero_grad(set_to_none=True)
        for round_idx in range(num_accumulation_rounds):
            with misc.ddp_sync(ddp, (round_idx == num_accumulation_rounds - 1)):
                if progressive:
                    p_cumsum = p_list.cumsum()
                    p_cumsum[-1] = 10.
                    prog_mask = (cur_nimg // 1000 / total_kimg) <= p_cumsum
                    patch_size = int(patch_list[prog_mask][0])
                    batch_mul_avg = batch_mul_dict[patch_size] // batch_mul_dict[img_resolution]
                else:
                    patch_size = int(np.random.choice(patch_list, p=p_list))

                # print(f"PATCH SIZE: {patch_size}")
                batch_mul = batch_mul_dict[patch_size] #// batch_mul_dict[img_resolution]
                images, labels = [], []
                for _ in range(batch_mul):
                    images_, labels_ = next(dataset_iterator)
                    images.append(images_), labels.append(labels_)
                images, labels = torch.cat(images, dim=0), torch.cat(labels, dim=0)
                del images_, labels_
                images = images.to(device).to(torch.float32)

                if train_on_latents:
                    with torch.no_grad():
                        images = img_vae.encode(images)['latent_dist'].sample()
                        images = latent_scale_factor * images

                labels = labels.to(device)
                
                #added for full-image support
                if isinstance(loss_fn, Patch_EDMLoss):
                    loss = loss_fn(net=ddp, images=images, patch_size=patch_size, resolution=img_resolution,
                               labels=labels, augment_pipe=augment_pipe)
                else:
                    loss = loss_fn(net=ddp, images=images, labels=labels, augment_pipe=augment_pipe)

                training_stats.report('Loss/loss', loss)
                loss.sum().mul(loss_scaling / batch_gpu_total / batch_mul).backward()

        # Update weights.
        for g in optimizer.param_groups:
            g['lr'] = optimizer_kwargs['lr'] * min(cur_nimg / max(lr_rampup_kimg * 1000, 1e-8), 1)
        for param in net.parameters():
            if param.grad is not None:
                torch.nan_to_num(param.grad, nan=0, posinf=1e5, neginf=-1e5, out=param.grad)
        optimizer.step()

        # Update EMA.
        ema_halflife_nimg = ema_halflife_kimg * 1000
        if ema_rampup_ratio is not None:
            ema_halflife_nimg = min(ema_halflife_nimg, cur_nimg * ema_rampup_ratio)
        ema_beta = 0.5 ** (batch_size * batch_mul_avg / max(ema_halflife_nimg, 1e-8))
        for p_ema, p_net in zip(ema.parameters(), net.parameters()):
            p_ema.copy_(p_net.detach().lerp(p_ema, ema_beta))

        # Perform maintenance tasks once per tick.
        cur_nimg += int(batch_size * batch_mul_avg)
        done = (cur_nimg >= total_kimg * 1000)
        if (not done) and (cur_tick != 0) and (cur_nimg < tick_start_nimg + kimg_per_tick * 1000):
            continue

        # Print status line, accumulating the same information in training_stats.
        tick_end_time = time.time()
        fields = []
        fields += [f"tick {training_stats.report0('Progress/tick', cur_tick):<5d}"]
        fields += [f"kimg {training_stats.report0('Progress/kimg', cur_nimg / 1e3):<9.1f}"]
        fields += [f"loss {loss.mean().item():<9.3f}"]
        fields += [f"time {dnnlib.util.format_time(training_stats.report0('Timing/total_sec', tick_end_time - start_time)):<12s}"]
        fields += [f"sec/tick {training_stats.report0('Timing/sec_per_tick', tick_end_time - tick_start_time):<7.1f}"]
        fields += [f"sec/kimg {training_stats.report0('Timing/sec_per_kimg', (tick_end_time - tick_start_time) / (cur_nimg - tick_start_nimg) * 1e3):<7.2f}"]
        fields += [f"maintenance {training_stats.report0('Timing/maintenance_sec', maintenance_time):<6.1f}"]
        fields += [f"cpumem {training_stats.report0('Resources/cpu_mem_gb', psutil.Process(os.getpid()).memory_info().rss / 2**30):<6.2f}"]
        fields += [f"gpumem {training_stats.report0('Resources/peak_gpu_mem_gb', torch.cuda.max_memory_allocated(device) / 2**30):<6.2f}"]
        fields += [f"reserved {training_stats.report0('Resources/peak_gpu_mem_reserved_gb', torch.cuda.max_memory_reserved(device) / 2**30):<6.2f}"]
        torch.cuda.reset_peak_memory_stats()
        dist.print0(' '.join(fields))
        
        if dist.get_rank() == 0:  ### NEW
            wandb.log({
                "loss": loss.mean().item(),
                "kimg": cur_nimg / 1e3,
                "tick": cur_tick,
            }, step=cur_nimg)

        # Check for abort.
        if (not done) and dist.should_stop():
            done = True
            dist.print0()
            dist.print0('Aborting...')

        # Save network snapshot.
        if (snapshot_ticks is not None) and (done or cur_tick % snapshot_ticks == 0):
            data = dict(ema=ema, loss_fn=loss_fn, augment_pipe=augment_pipe, dataset_kwargs=dict(dataset_kwargs))
            for key, value in data.items():
                if isinstance(value, torch.nn.Module):
                    value = copy.deepcopy(value).eval().requires_grad_(False)
                    misc.check_ddp_consistency(value)
                    data[key] = value.cpu()
                del value # conserve memory
            if dist.get_rank() == 0:
                with open(os.path.join(run_dir, f'network-snapshot-{cur_nimg//1000:06d}.pkl'), 'wb') as f:
                    pickle.dump(data, f)
                    
                # seeds = [0, 1, 2, 3, 4, 5, 6, 7]
                # grid_tensor = generate_uncond_grid(
                #     net=ema,
                #     seeds=seeds,
                #     device=device,
                #     num_steps=70,
                #     resolution=384,
                #     psize=96,
                #     pad=96
                # )
                
                # grid_np = grid_tensor.permute(1, 2, 0).numpy()
                # wandb.log({"uncond_grid": [wandb.Image(grid_np, caption="Unconditional Grid")]}, step=cur_nimg)

                ## NEW
                samples_cplx = dps_uncond(
                    net=ema,           # or net, but typically EMA is used for sampling
                    batch_size=1,      # small batch
                    resolution=384,    # match training
                    psize=96,
                    pad=96,
                    num_steps=65,      # fewer steps for speed
                    sigma_min=0.003,
                    sigma_max=10,
                    rho=7,
                    device=device,
                )
                
                samples_cpu = samples_cplx.cpu()
                wandb_images = []
                
                for i, cplx_im in enumerate(samples_cpu):
                    mag = torch.abs(cplx_im.squeeze(0)).numpy()
                    mag_clip = np.clip(mag, 0, 1)
                    # print(f"mag output: {mag.shape}")
                    
                    wandb_images.append(wandb.Image(mag_clip, caption=f"Uncond Sample {i} (mag)"))
                    
                wandb.log({"uncond_samples": wandb_images}, step=cur_nimg)
                        
            del data # conserve memory

        # Save full dump of the training state.
        if (state_dump_ticks is not None) and (done or cur_tick % state_dump_ticks == 0) and cur_tick != 0 and dist.get_rank() == 0:
            torch.save(dict(net=net, optimizer_state=optimizer.state_dict()), os.path.join(run_dir, f'training-state-{cur_nimg//1000:06d}.pt'))

        # Update logs.
        training_stats.default_collector.update()
        if dist.get_rank() == 0:
            if stats_jsonl is None:
                stats_jsonl = open(os.path.join(run_dir, 'stats.jsonl'), 'at')
            stats_jsonl.write(json.dumps(dict(training_stats.default_collector.as_dict(), timestamp=time.time())) + '\n')
            stats_jsonl.flush()
        dist.update_progress(cur_nimg // 1000, total_kimg)

        # Update state.
        cur_tick += 1
        tick_start_nimg = cur_nimg
        tick_start_time = time.time()
        maintenance_time = tick_start_time - tick_end_time
        if done:
            break

    # Done.
    dist.print0()
    dist.print0('Exiting...')

#----------------------------------------------------------------------------
