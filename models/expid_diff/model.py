import torch
import torch.nn as nn
from models.expid_diff.autoencoder import Autoencoder
from models.expid_diff.source_encoder import SourceEncoder
from models.expid_diff.expression_embedding import ExpressionEmbedding
from models.expid_diff.conditioning import ConditioningModule
from models.expid_diff.unet import UNet
from models.expid_diff.diffusion import DiffusionProcess

class ExpIDDiff(nn.Module):
    def __init__(self, latent_channels=16, cond_channels=320, time_dim=128, num_timesteps=1000):
        super().__init__()
        self.latent_channels = latent_channels
        self.cond_channels = cond_channels

        # Initialize submodules
        self.autoencoder = Autoencoder(latent_channels=latent_channels)
        self.source_encoder = SourceEncoder(out_channels=cond_channels)
        self.expression_embedding = ExpressionEmbedding(embedding_dim=256)
        self.conditioning_module = ConditioningModule(source_channels=cond_channels, expr_dim=256, out_channels=cond_channels)
        self.unet = UNet(latent_channels=latent_channels, cond_channels=cond_channels, time_dim=time_dim)
        self.diffusion = DiffusionProcess(num_timesteps=num_timesteps)

    def forward(self, x_target, x_source, face_embedding, expression):
        """
        Training forward pass.
        Args:
            x_target: Target expression crop [B, 3, 256, 256]
            x_source: Source face crop [B, 3, 256, 256]
            face_embedding: Pre-calculated ArcFace vector [B, 512]
            expression: Expression indices or string labels [B]
        """
        # 1. Encode target to latent space
        with torch.no_grad():
            z_target = self.autoencoder.encode(x_target) # [B, 16, 32, 32]
            
        # 2. Encode source identity conditioning
        source_feats = self.source_encoder(x_source, face_embedding) # [B, 320, 32, 32]
        
        # 3. Get expression embedding
        expr_emb = self.expression_embedding(expression) # [B, 256]
        
        # 4. Fuse conditioning features
        spatial_cond, global_cond = self.conditioning_module(source_feats, expr_emb) # [B, 320, 32, 32], [B, 320]
        
        # 5. Sample random timesteps
        device = x_target.device
        t = torch.randint(0, self.diffusion.num_timesteps, (x_target.shape[0],), device=device).long()
        
        # 6. Compute noise reconstruction loss
        loss = self.diffusion.p_losses(
            model=self.unet,
            x_0=z_target,
            t=t,
            spatial_cond=spatial_cond,
            global_cond=global_cond
        )
        return loss

    @torch.no_grad()
    def sample(self, x_source, face_embedding, expressions, num_steps=50, batch_mode="sequential", micro_batch_size=2):
        """
        Inference sampling loop.
        Args:
            x_source: Source face crop [1, 3, 256, 256] or [num_exprs, 3, 256, 256]
            face_embedding: Pre-calculated ArcFace vector [1, 512] or [num_exprs, 512]
            expressions: List of expression strings or indices to generate
            num_steps: DDIM sampling steps (e.g. 50)
            batch_mode: "sequential", "full", or "micro"
            micro_batch_size: size of micro-batches if batch_mode == "micro"
        Returns:
            outputs: Dictionary of mapping expression_label/index -> generated image [3, 256, 256] (values in [0, 1])
        """
        device = x_source.device
        num_exprs = len(expressions)
        
        # We will collect generated tensors
        generated_images = []
        
        # Determine batch chunks based on VRAM batch_mode
        if batch_mode == "full":
            chunks = [expressions]
        elif batch_mode == "micro":
            chunks = [expressions[i:i + micro_batch_size] for i in range(0, num_exprs, micro_batch_size)]
        else: # "sequential"
            chunks = [[expr] for expr in expressions]
            
        start_idx = 0
        for chunk in chunks:
            chunk_size = len(chunk)
            
            # Slice or repeat x_source for this chunk
            if x_source.shape[0] == num_exprs:
                chunk_x_source = x_source[start_idx : start_idx + chunk_size]
            else:
                chunk_x_source = x_source.repeat(chunk_size, 1, 1, 1)
                
            # Slice or repeat face_embedding for this chunk
            if face_embedding.shape[0] == num_exprs:
                chunk_face_embedding = face_embedding[start_idx : start_idx + chunk_size]
            else:
                chunk_face_embedding = face_embedding.repeat(chunk_size, 1)
            
            # Encode source face for the chunk
            chunk_source_feats = self.source_encoder(chunk_x_source, chunk_face_embedding)
            
            # Embed target expressions
            expr_emb = self.expression_embedding(chunk) # [chunk_size, 256]
            
            # Fuse conditioning
            spatial_cond, global_cond = self.conditioning_module(chunk_source_feats, expr_emb)
            
            # Draw latent noise through DDIM
            latent_shape = (chunk_size, self.latent_channels, 32, 32)
            z_gen = self.diffusion.ddim_sample(
                model=self.unet,
                shape=latent_shape,
                spatial_cond=spatial_cond,
                global_cond=global_cond,
                steps=num_steps
            )
            
            # Decode latents to images
            chunk_gen_images = self.autoencoder.decode(z_gen) # [chunk_size, 3, 256, 256]
            generated_images.append(chunk_gen_images)
            
            start_idx += chunk_size
            
        # Concatenate chunks
        generated_images = torch.cat(generated_images, dim=0) # [num_exprs, 3, 256, 256]
        
        # Return mapped outputs
        return {expr: generated_images[i] for i, expr in enumerate(expressions)}
