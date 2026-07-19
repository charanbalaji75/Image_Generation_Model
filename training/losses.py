import torch
import torch.nn as nn
import torch.nn.functional as F

def autoencoder_loss(recon_x, x, l1_weight=0.5):
    """
    Combined MSE and L1 loss for sharper autoencoder reconstruction.
    """
    mse = F.mse_loss(recon_x, x)
    l1 = F.l1_loss(recon_x, x)
    return mse + l1_weight * l1

def diffusion_loss(noise_pred, noise):
    """
    Standard noise prediction MSE loss.
    """
    return F.mse_loss(noise_pred, noise)
