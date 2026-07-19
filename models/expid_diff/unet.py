import torch
import torch.nn as nn

class UNetResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, channels)
        self.act1 = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, channels)
        self.act2 = nn.SiLU(inplace=True)

    def forward(self, x):
        h = self.conv1(x)
        h = self.norm1(h)
        h = self.act1(h)
        h = self.conv2(h)
        h = self.norm2(h)
        return self.act2(x + h)

class TimestepEmbedding(nn.Module):
    def __init__(self, num_timesteps=1000, embedding_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(num_timesteps, embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.SiLU(inplace=True),
            nn.Linear(embedding_dim, embedding_dim)
        )

    def forward(self, t):
        return self.mlp(self.embedding(t))

class UNet(nn.Module):
    def __init__(self, latent_channels=16, cond_channels=320, time_dim=128):
        super().__init__()
        self.time_emb = TimestepEmbedding(num_timesteps=1000, embedding_dim=time_dim)

        # Concatenate latent + spatial conditioning: 16 + 320 = 336 channels
        self.in_proj = nn.Conv2d(latent_channels + cond_channels, 128, kernel_size=3, padding=1)

        # Down Blocks
        self.down_block1 = UNetResBlock(128)
        self.t_proj1 = nn.Linear(time_dim, 128)
        self.g_proj1 = nn.Linear(cond_channels, 128)

        self.downsample1 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1) # -> 16x16
        self.down_block2 = UNetResBlock(256)
        self.t_proj2 = nn.Linear(time_dim, 256)
        self.g_proj2 = nn.Linear(cond_channels, 256)

        # Bottleneck / Mid
        self.downsample2 = nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1) # -> 8x8
        self.mid_block = UNetResBlock(512)
        self.t_proj_mid = nn.Linear(time_dim, 512)
        self.g_proj_mid = nn.Linear(cond_channels, 512)

        # Up Blocks
        self.upsample1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True) # -> 16x16
        self.up_proj1 = nn.Conv2d(512 + 256, 256, kernel_size=3, padding=1)
        self.up_block1 = UNetResBlock(256)
        self.t_proj_up1 = nn.Linear(time_dim, 256)
        self.g_proj_up1 = nn.Linear(cond_channels, 256)

        self.upsample2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True) # -> 32x32
        self.up_proj2 = nn.Conv2d(256 + 128, 128, kernel_size=3, padding=1)
        self.up_block2 = UNetResBlock(128)
        self.t_proj_up2 = nn.Linear(time_dim, 128)
        self.g_proj_up2 = nn.Linear(cond_channels, 128)

        # Output projection back to latent channels
        self.out_proj = nn.Conv2d(128, latent_channels, kernel_size=3, padding=1)

    def forward(self, x_t, t, spatial_cond, global_cond):
        """
        Args:
            x_t: noisy latent [B, 16, 32, 32]
            t: timestep tensor [B] (integers)
            spatial_cond: tensor [B, 320, 32, 32]
            global_cond: tensor [B, 320]
        """
        # Embed timestep
        t_emb = self.time_emb(t) # [B, time_dim]

        # Input block: concatenate noisy latent and spatial conditioning
        h = torch.cat([x_t, spatial_cond], dim=1) # [B, 16 + 320, 32, 32]
        h = self.in_proj(h) # [B, 128, 32, 32]

        # Down Block 1
        h1 = self.down_block1(h)
        # Inject timestep and global conditioning
        cond1 = self.t_proj1(t_emb) + self.g_proj1(global_cond)
        h1 = h1 + cond1.view(cond1.shape[0], cond1.shape[1], 1, 1)

        # Down Block 2
        h2 = self.downsample1(h1) # [B, 256, 16, 16]
        h2 = self.down_block2(h2)
        cond2 = self.t_proj2(t_emb) + self.g_proj2(global_cond)
        h2 = h2 + cond2.view(cond2.shape[0], cond2.shape[1], 1, 1)

        # Bottleneck / Mid
        h_mid = self.downsample2(h2) # [B, 512, 8, 8]
        h_mid = self.mid_block(h_mid)
        cond_mid = self.t_proj_mid(t_emb) + self.g_proj_mid(global_cond)
        h_mid = h_mid + cond_mid.view(cond_mid.shape[0], cond_mid.shape[1], 1, 1)

        # Up Block 1
        h_up = self.upsample1(h_mid) # [B, 512, 16, 16]
        h_up = torch.cat([h_up, h2], dim=1) # skip connect -> [B, 512 + 256, 16, 16]
        h_up = self.up_proj1(h_up) # [B, 256, 16, 16]
        h_up = self.up_block1(h_up)
        cond_up1 = self.t_proj_up1(t_emb) + self.g_proj_up1(global_cond)
        h_up = h_up + cond_up1.view(cond_up1.shape[0], cond_up1.shape[1], 1, 1)

        # Up Block 2
        h_up2 = self.upsample2(h_up) # [B, 256, 32, 32]
        h_up2 = torch.cat([h_up2, h1], dim=1) # skip connect -> [B, 256 + 128, 32, 32]
        h_up2 = self.up_proj2(h_up2) # [B, 128, 32, 32]
        h_up2 = self.up_block2(h_up2)
        cond_up2 = self.t_proj_up2(t_emb) + self.g_proj_up2(global_cond)
        h_up2 = h_up2 + cond_up2.view(cond_up2.shape[0], cond_up2.shape[1], 1, 1)

        # Output projection
        return self.out_proj(h_up2)
