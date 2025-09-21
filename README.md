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
2. Begin by downloading the brain, multicoil training and validation datasets from the [NYU Langone Health fastMRI Dataset](https://fastmri.med.nyu.edu/) to the above directory. In this work, we use *brain_multicoil_train_batch_9* and *brain_multicoil_val_batch_1*. 
3. Unzip the files to get sets of training and validation ```.h5``` files. 
4. Run the following commands from ROOT to generate the each dataset: 
  - Training: 
  ```bash
  python data/brain_train_data.py --h5_folder /data/datasets/multicoil_train --num_slices 1 --output_root /data/datasets/fastmri --max_volumes 200
  ```
  - Validation: 
  ```bash
  python data/brain_val_data.py --h5_folder /data/datasets/multicoil_val  --output_root /data/datasets/fastmri --contrast t2
  ```

### Train Patch Diffusion
To train PaDIS-MRI or FastMRI-EDM from scratch, modify the shell scripts [train_padis.sh](./bash/train_padis.sh) or [train_edm.sh](./bash/train_edm.sh) with your data and output paths as well as desired hyperparameters. The default settings are those used in our paper. 

From ROOT, run:
```bash
bash bash/train_padis.sh
```

```bash
bash bash/train_edm.sh
```

[Wandb](https://wandb.ai/) can be used to track progress. Please see the relevant training scripts ([fastmri-train.py](./train/fastmri-edm/train.py) and [padismri-train.py](./train/padis-mri/train.py)) for more information on the hyperparameters.

### Evaluation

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
