import torch
import torch.nn as nn
import torch.nn.functional as F

class DiffusionProcess(nn.Module):
    def __init__(self, num_timesteps=1000, beta_start=1e-4, beta_end=0.02):
        super().__init__()
        self.num_timesteps = num_timesteps
        
        # Register buffers so they are moved to GPU automatically with the model
        betas = torch.linspace(beta_start, beta_end, num_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        
        # Calculations for diffusion q(x_t | x_0) and others
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("log_one_minus_alphas_cumprod", torch.log(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1.0))
        
        # Posterior variance q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer("posterior_log_variance_clipped", torch.log(posterior_variance.clamp(min=1e-20)))
        
        # Coefficients for posterior mean
        self.register_buffer("posterior_mean_coef1", betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        self.register_buffer("posterior_mean_coef2", (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod))

    def q_sample(self, x_0, t, noise=None):
        """Forward diffusion pass: sample q(x_t | x_0)"""
        if noise is None:
            noise = torch.randn_like(x_0)
            
        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        
        return sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise

    def p_losses(self, model, x_0, t, spatial_cond, global_cond, noise=None):
        """Compute reconstruction MSE loss on noise prediction"""
        if noise is None:
            noise = torch.randn_like(x_0)
            
        x_t = self.q_sample(x_0=x_0, t=t, noise=noise)
        predicted_noise = model(x_t, t, spatial_cond, global_cond)
        
        return F.mse_loss(noise, predicted_noise)

    @torch.no_grad()
    def ddim_sample(self, model, shape, spatial_cond, global_cond, steps=50, eta=0.0):
        """
        Fast DDIM Sampler
        Args:
            model: denoising unet model
            shape: shape of latents [B, C, H, W]
            spatial_cond: spatial conditioning tensor [B, out_channels, H, W]
            global_cond: global conditioning vector [B, out_channels]
            steps: number of DDIM steps (e.g. 50)
            eta: parameter for deterministic vs stochastic sampling (0.0 is deterministic DDIM)
        """
        device = self.alphas_cumprod.device
        b = shape[0]
        
        # Sequence of timesteps to sample
        times = torch.linspace(self.num_timesteps - 1, 0, steps + 1).long().to(device)
        
        # Start with random noise
        img = torch.randn(shape, device=device)
        
        for i in range(steps):
            t = torch.full((b,), times[i], device=device, dtype=torch.long)
            t_next = torch.full((b,), times[i+1], device=device, dtype=torch.long)
            
            # Predict noise
            pred_noise = model(img, t, spatial_cond, global_cond)
            
            alpha_bar = self._extract(self.alphas_cumprod, t, img.shape)
            alpha_bar_next = self._extract(self.alphas_cumprod, t_next, img.shape)
            
            # Predict x_0
            pred_x0 = (img - torch.sqrt(1.0 - alpha_bar) * pred_noise) / torch.sqrt(alpha_bar)
            
            # DDIM variance (sigma)
            if eta > 0.0:
                sigma = eta * torch.sqrt((1.0 - alpha_bar_next) / (1.0 - alpha_bar)) * torch.sqrt((1.0 - alpha_bar_next / alpha_bar).clamp(min=0.0))
            else:
                sigma = torch.zeros_like(alpha_bar)
            
            # Direction pointing to x_t
            dir_xt = torch.sqrt((1.0 - alpha_bar_next - sigma**2).clamp(min=0.0)) * pred_noise
            
            # Add stochastic noise if eta > 0  (use .mean().item() to get a plain Python float)
            noise = torch.randn_like(img) if sigma.mean().item() > 0 else torch.zeros_like(img)
            
            # Compute x_{t-1}
            img = torch.sqrt(alpha_bar_next) * pred_x0 + dir_xt + sigma * noise
            
        return img

    def _extract(self, a, t, x_shape):
        """Extract coefficients at timestep t and reshape to [B, 1, 1, 1] for broadcasting"""
        b, *_ = t.shape
        out = a.gather(-1, t)
        return out.reshape(b, *((1,) * (len(x_shape) - 1)))
