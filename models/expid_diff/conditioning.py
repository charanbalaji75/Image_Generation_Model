import torch
import torch.nn as nn

class ConditioningModule(nn.Module):
    def __init__(self, source_channels=320, expr_dim=256, out_channels=320):
        super().__init__()
        # Project expression embedding to match conditioning channels
        self.expr_projector = nn.Sequential(
            nn.Linear(expr_dim, out_channels),
            nn.ReLU(inplace=True),
            nn.Linear(out_channels, out_channels)
        )
        
        # Spatial fusion block
        self.spatial_fusion = nn.Sequential(
            nn.Conv2d(source_channels + out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        )

    def forward(self, source_feats, expr_emb):
        """
        Args:
            source_feats: tensor [B, source_channels, 32, 32]
            expr_emb: tensor [B, expr_dim]
        Returns:
            spatial_cond: tensor [B, out_channels, 32, 32]
            global_cond: tensor [B, out_channels]
        """
        # Project expression embedding
        global_cond = self.expr_projector(expr_emb) # [B, out_channels]
        
        # Expand global conditioning spatially
        B, C, H, W = source_feats.shape
        global_cond_expanded = global_cond.view(B, -1, 1, 1).expand(-1, -1, H, W)
        
        # Concatenate and fuse
        merged = torch.cat([source_feats, global_cond_expanded], dim=1) # [B, source_channels + out_channels, H, W]
        spatial_cond = self.spatial_fusion(merged) # [B, out_channels, H, W]
        
        return spatial_cond, global_cond
