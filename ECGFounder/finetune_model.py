from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from net1d import Net1D


ECGFOUNDER_HF_REPO = "PKUDigitalHealth/ECGFounder"
ECGFOUNDER_12LEAD_FILENAME = "12_lead_ECGFounder.pth"
ECGFOUNDER_1LEAD_FILENAME = "1_lead_ECGFounder.pth"


def resolve_ecgfounder_checkpoint(
  pth=None,
  *,
  hf_repo=ECGFOUNDER_HF_REPO,
  hf_filename=ECGFOUNDER_12LEAD_FILENAME,
):
  if pth is not None:
    path = Path(pth).expanduser()
    if not path.exists():
      raise FileNotFoundError(path)
    return path

  try:
    from huggingface_hub import hf_hub_download
  except ImportError as exc:
    raise ImportError(
      "Install huggingface_hub or pass a local checkpoint path. "
      "Example: pip install huggingface_hub"
    ) from exc

  return Path(hf_hub_download(repo_id=hf_repo, filename=hf_filename))


def ft_12lead_ECGFounder(
  device,
  pth=None,
  n_classes=1,
  linear_prob=False,
  hf_repo=ECGFOUNDER_HF_REPO,
  hf_filename=ECGFOUNDER_12LEAD_FILENAME,
):
  model = Net1D(
      in_channels=12, 
      base_filters=64, 
      ratio=1, 
      filter_list=[64,160,160,400,400,1024,1024],    
      m_blocks_list=[2,2,2,3,3,4,4], 
      kernel_size=16, 
      stride=2, 
      groups_width=16,
      verbose=False, 
      use_bn=False,
      use_do=False,
      n_classes=n_classes)

  pth = resolve_ecgfounder_checkpoint(pth, hf_repo=hf_repo, hf_filename=hf_filename)
  checkpoint = torch.load(pth, map_location=device, weights_only=False)
  state_dict = checkpoint['state_dict']

  state_dict = {k: v for k, v in state_dict.items() if not k.startswith('dense.')} 

  model.load_state_dict(state_dict, strict=False)

  model.dense = nn.Linear(model.dense.in_features, n_classes).to(device)
  # freezing model
  if linear_prob == True: 
    for name, param in model.named_parameters():
        if 'dense' not in name:  # no freezing last layer
            param.requires_grad = False

  model.to(device)

  return model


def ft_1lead_ECGFounder(
  device,
  pth=None,
  n_classes=1,
  linear_prob=False,
  hf_repo=ECGFOUNDER_HF_REPO,
  hf_filename=ECGFOUNDER_1LEAD_FILENAME,
):
  model = Net1D(
      in_channels=1, 
      base_filters=64,
      ratio=1, 
      filter_list=[64,160,160,400,400,1024,1024],   
      m_blocks_list=[2,2,2,3,3,4,4],   
      kernel_size=16, 
      stride=2, 
      groups_width=16,
      verbose=False, 
      use_bn=False,
      use_do=False,
      n_classes=n_classes)

  pth = resolve_ecgfounder_checkpoint(pth, hf_repo=hf_repo, hf_filename=hf_filename)
  checkpoint = torch.load(pth, map_location=device, weights_only=False)
  state_dict = checkpoint['state_dict']

  state_dict = {k: v for k, v in state_dict.items() if not k.startswith('dense.')} 

  model.load_state_dict(state_dict, strict=False)

  model.dense = nn.Linear(model.dense.in_features, n_classes).to(device)

  if linear_prob == True: 
    for name, param in model.named_parameters():
        if 'dense' not in name:  # no freezing last layer
            param.requires_grad = False
  model.to(device)

  return model
