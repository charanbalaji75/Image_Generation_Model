import torch
import torch.nn as nn

class SourceEncoder(nn.Module):
    def __init__(self, emb_in_dim=512, emb_out_dim=256, out_channels=320):
        super().__init__()
        # MLP to project the 512-dim ArcFace embedding
        self.embedding_projector = nn.Sequential(
            nn.Linear(emb_in_dim, emb_out_dim),
            nn.ReLU(inplace=True),
            nn.Linear(emb_out_dim, emb_out_dim),
            nn.ReLU(inplace=True)
        )

        # Small CNN to extract spatial features from the 256x256 source face image
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # -> 128x128
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), # -> 64x64
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1), # -> 32x32
            nn.ReLU(inplace=True)
        )

        # Final projection to match target out_channels
        self.final_proj = nn.Conv2d(64 + emb_out_dim, out_channels, kernel_size=3, padding=1)

    def forward(self, x_source, face_embedding):
        """
        Args:
            x_source: tensor [B, 3, 256, 256]
            face_embedding: tensor [B, 512]
        Returns:
            conditioning: tensor [B, out_channels, 32, 32]
        """
        # Extract spatial image features
        img_feats = self.image_encoder(x_source) # [B, 64, 32, 32]
        
        # Project vector embedding
        vec_feats = self.embedding_projector(face_embedding) # [B, emb_out_dim]
        
        # Expand vector features to match spatial dimension of image features
        B, C, H, W = img_feats.shape
        vec_feats_expanded = vec_feats.view(B, -1, 1, 1).expand(-1, -1, H, W)
        
        # Concatenate and project
        merged = torch.cat([img_feats, vec_feats_expanded], dim=1) # [B, 64 + emb_out_dim, 32, 32]
        return self.final_proj(merged) # [B, out_channels, 32, 32]
