import torch
import numpy as np
import sys
import scipy
import torch.nn.functional as F
from matplotlib import pyplot as plt

sys.path.append('/home/rohan/PaDIS/odlstuff')
from fanbeam import *
from parbeam import *
from functools import partial
import math

class MRI_utils_no_mask:
    def __init__(self, maps):
        """
        Initialize MRI utilities without masking.
        
        Args:
            maps: Sensitivity maps
        """
        self.maps = maps
        # No mask parameter

    def forward(self, x):
        """
        Forward operation: image to k-space without masking.
        
        Args:
            x: Input image in real-valued tensor format [B, 2, H, W]
        
        Returns:
            K-space data
        """
        # Convert real-valued input to complex
        x_cplx = torch.view_as_complex(x.permute(0, -2, -1, 1).contiguous())[:, None, ...]
        
        # Apply sensitivity maps
        coil_imgs = self.maps * x_cplx
        
        # Transform to k-space
        coil_ksp = fft(coil_imgs)
        
        # No masking applied
        return coil_ksp

    def adjoint(self, y):
        """
        Adjoint operation: k-space to image without masking.
        
        Args:
            y: Input k-space data
        
        Returns:
            Reconstructed image
        """
        # No masking applied
        coil_imgs = ifft(y)
        
        # Combine coil images
        img_out = torch.sum(torch.conj(self.maps) * coil_imgs, dim=1)  # Sum over coil dimension
        
        return img_out[:, None, ...]

class MRI_utils:
    def __init__(self, mask, maps):
        self.mask = mask
        self.maps = maps

    def forward(self,x):
        x_cplx = torch.view_as_complex(x.permute(0,-2,-1,1).contiguous())[:,None,...]
        # print(f"x_cplx shape: {x_cplx.shape}")
        # x_cplx = x
        coil_imgs = self.maps*x_cplx
        coil_ksp = fft(coil_imgs)
        sampled_ksp = self.mask*coil_ksp
        return sampled_ksp

    """
    y is in masked k-space.
    - Run adjoint on k-space
    - Run forward on output (this output should be same as input)
    
    """
    def adjoint(self,y):
        sampled_ksp = self.mask*y
        # sampled_ksp = y
        coil_imgs = ifft(sampled_ksp)
        img_out = torch.sum(torch.conj(self.maps)*coil_imgs,dim=1) #sum over coil dimension

        return img_out[:,None,...]
    

def fft(x):
    x = torch.fft.fft2(x, dim=(-2, -1), norm='ortho')
    return x

def ifft(x):
    x = torch.fft.ifft2(x, dim=(-2, -1), norm='ortho')
    return x

def fftmod(x):
    x[...,::2,:] *= -1
    x[...,:,::2] *= -1
    return x



class InverseOperator(object):
    def __init__(self, imsize, name, views=10, channels=1, blursize=5, scale_factor=2):
        self.imsize = imsize
        self.name = name
        self.views = views
        self.channels = channels
        # if name == 'ct_parbeam':
        #     self.radon_sv = parbeam([imsize, imsize], views, 512)
        # elif name == 'ct_fanbeam':
        #     self.radon_sv = fanbeam([imsize, imsize], views, 512)
        # elif name == 'lact':
        #     self.radon_sv = parbeam([imsize, imsize], views, 512, lact=True)
        # elif name == 'deblur_uniform':
        #     return NotImplementedError

        # elif name == 'super':
        #     return NotImplementedError

        # elif name == 'denoise':
        #     pass
        # else:
        #     return NotImplementedError

    # Forward Model is currently: PFx
    
    def A(self, x, mask=None):
        # if self.name == 'ct_parbeam' or self.name == 'ct_fanbeam' or self.name == 'lact':
        #     x2 = torch.unsqueeze(torch.clone(x), 0)
        #     out = self.radon_sv.Atimes(x2)
        #     return torch.squeeze(out, dim=0)
        # elif self.name == 'denoise':
        #     return x
        
        # print(x.shape) # Assuming 1, 384, 384
        
        # x_cplx = torch.view_as_complex(x)
       #  print(x_cplx.shape)

        Fx = fft(x.squeeze(0))
        # print(f"Fx shape: {Fx.shape}, mask shape: {mask.shape}")
        y = mask * Fx[None]               # PFx
        return y
            
        # if True:
        #     fig = plt.figure()
        #     plt.imshow(torch.abs(y).cpu(), vmax=0.1)
        #     plt.savefig("/home/rohan/mri/fft_Fx.png")
                        
        # return 0
            
        
        # return NotImplementedError

    def AT(self, y, mask):
        
        # if self.name == 'ct_parbeam' or self.name == 'ct_fanbeam' or self.name == 'lact':
        #     y2 = torch.unsqueeze(y, 0)
        #     out = self.radon_sv.ATtimes(y2)
        #     return torch.squeeze(out, 0)
        # elif self.name == 'denoise':
        #     return y
        # return NotImplementedError
        y = mask * y
        x_transpose = ifft(y.squeeze(0))
        return torch.abs(x_transpose[None])

    def Adagger(self, y, mask):
        # if self.name == 'ct_parbeam' or self.name == 'ct_fanbeam' or self.name == 'lact':
        #     y2 = torch.unsqueeze(y, 0)
        #     out = self.radon_sv.Adagger(y2)
        #     return torch.squeeze(out, 0)
        # elif self.name == 'denoise':
        #     return y

        y = mask * y
        x_transpose = ifft(y.squeeze(0))
        return torch.abs(x_transpose[None])