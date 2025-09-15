import torch
import os

path = "/home/rohan/PaDIS/training-runs/00081-aapm_3-uncond-ddpmpp-pedm-gpus1-batch4-fp32/network-snapshot-001421.pkl"
ckpt = torch.load(path, map_location="cpu")

# dig out the state‐dict
if isinstance(ckpt, dict):
    if "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    elif "model" in ckpt and hasattr(ckpt["model"], "state_dict"):
        sd = ckpt["model"].state_dict()
    else:
        sd = ckpt
else:
    # weird case: checkpoint is itself a model
    sd = ckpt.state_dict() if hasattr(ckpt, "state_dict") else {}

# count parameters
total = sum(t.numel() for t in sd.values() if hasattr(t, "numel"))
print(f"Total params: {total:,}")

