## PaDIS-MRI: Patch-Based Diffusion for Data-Efficient, Radiologist-Preferred MRI Reconstruction<br>

<!-- Our work has been accepted to [Neurips 2024](https://nips.cc/virtual/2024/poster/95843).  -->

![Teaser image](./docs/data_efficiency.png)

**PaDIS-MRI: Patch-Based Diffusion for Data-Efficient, Radiologist-Preferred MRI Reconstruction**<br>
Rohan Sanda, Asad Aali, Andrew Johnston, Eduardo Reis, Gordon Wetzstein, Sara Fridovich-Keil
<br>https://arxiv.org/TBD <br>

Abstract: *Magnetic resonance imaging (MRI) requires long acquisition times, raising costs, reducing accessibility, and making scans more susceptible to motion artifacts. Diffusion probabilistic models that learn data-driven priors can potentially assist in reducing acquisition time. However, they typically require large training datasets that can be prohibitively expensive to collect. Patch-based diffusion models have shown promise in learning effective data-driven priors over small real-valued datasets, but have not yet demonstrated clinical value in MRI. We extend the Patch-based Diffusion Inverse Solver (PaDIS) to complex-valued, multi-coil MRI reconstruction, and compare it against a state-of-the-art (SOTA) whole-image diffusion baseline (FastMRI-EDM) for undersampled MRI reconstruction on the FastMRI brain dataset. We show that PaDIS-MRI models trained on small datasets of as few as 25 k-space images outperforms FastMRI-EDM on image quality metrics (PSNR, SSIM, NRMSE), pixel-level uncertainty, cross-contrast generalization, and robustness to severe k-space undersampling. In a blinded study with three radiologists, PaDIS-MRI reconstructions were chosen as diagnostically superior in 91.7% of cases, compared to baselines (i) FastMRI-EDM and (ii) classical convex reconstruction with wavelet sparsity. These findings highlight the potential of patch-based diffusion priors for high‐fidelity MRI reconstruction in data‐scarce clinical settings where diagnostic confidence matters.*


### Requirements
* Python libraries: See [environment.yml](./environment.yml) for exact library dependencies.
* Also see [BART Installation Guide](https://mrirecon.github.io/bart/installation.html) for help on installing the BART (Berkeley Advanced Reconstruction Toolbox) package for MRI reconstruction tools.

### Preparing datasets
1. Create a directory: ```mkdir /data/datasets/fastmri```. 
2. Begin by downloading the brain, multicoil training and validation datasets from the [NYU Langone Health fastMRI Dataset](https://fastmri.med.nyu.edu/) to the above directory. 
3. Unzip the files to get sets of training and validation ```.h5``` files. 
4. Run the following commands from ROOT to generate the each dataset: 
  - Training: ```python data/brain_train_data.py --h5_folder /data/datasets/multicoil_train --num_slices 1 --output_root /data/datasets/fastmri --max_volumes 200```
  - Validation: ```python data/brain_val_data.py --h5_folder /data/datasets/multicoil_val  --output_root /data/datasets/fastmri --contrast t2```

### Model setup
First, create a folder called `training-runs` in the base directory. This will be where checkpoints are stored.

*Please note that training and reconstruction of colored images is currently not supported but will be updated soon. Thanks for your patience!*

### Train Patch Diffusion

You can train new models using `train.py`. For example:

```.bash
# Train DDPM++ model using 4 GPUs with batch size of 16
torchrun --standalone --nproc_per_node=4 train.py --outdir=training-runs --data=mydata --cond=0 --arch=ddpmpp --batch=16 --lr=1e-4 --dropout=0.05 --augment=0 --real_p=0.5 --padding=1 --tick=2 --snap=10 --pad_width=64

```

Please see [train.py](./train.py) for more information on the hyperparameters.

### Image Reconstruction

After the checkpoint has been trained, perform image reconstruction with `inverse_nodist.py`. Create a new directory called image_dir containing png files consisting of the testing dataset; the reconstruction algorithm will be run on all images inside this directory. For example:
```.bash
# Perform 20 view CT reconstruction
python3 inverse_nodist.py --network=training-runs/67-ctaxial/network-snapshot-000800.pkl --outdir=results --image_dir=image_dir --image_size=256 --views=20 --name=ct_parbeam --steps=100 --sigma_min=0.003 --sigma_max=10 --zeta=0.3 --pad=24 --psize=56

```

Here is one checkpoint for [CT images](https://drive.google.com/file/d/1fJOcqnOw3EFPKj9vX_hdGvB8r-Oz4_yJ/view?usp=sharing).

## Citation

```
@article{sanda2025padis-mri,
  title={PaDIS-MRI: Patch-Based Diffusion for Data-Efficient, Radiologist-Preferred MRI Reconstruction},
  author={Sanda, Rohan and Aali, Asad and Johnston, Andrew and Reis, Eduardo and Wetzstein, Gordon and Fridovich-Keil, Sara},
  journal={arXiv preprint arXiv:TBD},
  year={2025}
}
```

## Acknowledgments

We thank the [PaDIS](https://neurips.cc/virtual/2024/poster/95843) and [Patch-Diffusion](https://github.com/Zhendong-Wang/Patch-Diffusion) authors for providing a great code base.
