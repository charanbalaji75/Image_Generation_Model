import cv2
import numpy as np
import torch
import torchvision.models as models
import torch.nn as nn
from PIL import Image

from utils.config import DEVICE

# Global variables for caching metric models
_lpips_model = None
_vgg_fallback = None

class VGGFallbackExtractor(nn.Module):
    """Lightweight VGG-16 feature distance extractor used as an LPIPS fallback."""
    def __init__(self):
        super().__init__()
        try:
            # Load pretrained VGG-16 feature extractor
            vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features
            self.slice1 = nn.Sequential(*list(vgg.children())[:4])   # layers 0-3 (conv1_2)
            self.slice2 = nn.Sequential(*list(vgg.children())[4:9])  # layers 4-8 (conv2_2)
            for param in self.parameters():
                param.requires_grad = False
        except Exception as e:
            print(f"Failed to load VGG fallback model: {e}")
            self.slice1 = None

    def forward(self, x, y):
        if self.slice1 is None:
            return 0.0
        h_x1 = self.slice1(x)
        h_y1 = self.slice1(y)
        h_x2 = self.slice2(h_x1)
        h_y2 = self.slice2(h_y1)
        
        # Mean squared error between VGG feature maps
        dist = torch.mean((h_x1 - h_y1) ** 2) + torch.mean((h_x2 - h_y2) ** 2)
        return dist

def calculate_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """Computes Structural Similarity Index (SSIM) between two BGR images."""
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
        
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY).astype(np.float64)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY).astype(np.float64)
    
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    
    mu1 = cv2.filter2D(g1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(g2, -1, window)[5:-5, 5:-5]
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = cv2.filter2D(g1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(g2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(g1 * g2, -1, window)[5:-5, 5:-5] - mu1_mu2
    
    num = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    ssim_map = num / den
    
    return float(np.mean(ssim_map))

def calculate_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """Computes Peak Signal-to-Noise Ratio (PSNR) between two BGR images."""
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    return float(cv2.PSNR(img1, img2))

def calculate_lpips(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Computes Learned Perceptual Image Patch Similarity (LPIPS).
    If the 'lpips' library is installed, it runs the official VGG model.
    Otherwise, it falls back to a custom PyTorch VGG-16 feature distance.
    """
    global _lpips_model, _vgg_fallback
    
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

    # Try official LPIPS package
    try:
        import lpips
        if _lpips_model is None:
            _lpips_model = lpips.LPIPS(net='vgg').to(DEVICE)
            
        t1 = torch.from_numpy(img1).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE) / 127.5 - 1.0
        t2 = torch.from_numpy(img2).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE) / 127.5 - 1.0
        
        with torch.no_grad():
            dist = _lpips_model(t1, t2)
        return float(dist.mean().cpu().item())
    except Exception:
        # Fallback to local VGG perceptual extractor
        try:
            if _vgg_fallback is None:
                _vgg_fallback = VGGFallbackExtractor().to(DEVICE)
                
            t1 = torch.from_numpy(img1).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE) / 255.0
            t2 = torch.from_numpy(img2).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE) / 255.0
            
            with torch.no_grad():
                dist = _vgg_fallback(t1, t2)
            return float(dist.cpu().item())
        except Exception:
            return 0.0

def calculate_identity_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Computes the Cosine Similarity between two InsightFace ArcFace face embeddings."""
    if emb1 is None or emb2 is None:
        return 0.0
    dot = np.dot(emb1, emb2)
    norm1 = np.linalg.norm(emb1)
    norm2 = np.linalg.norm(emb2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(dot / (norm1 * norm2))
