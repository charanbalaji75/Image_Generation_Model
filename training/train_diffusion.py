import os
import argparse
import torch
from torch.utils.data import DataLoader

from training.dataset import ExpressionDataset
from models.expid_diff.model import ExpIDDiff
from utils.config import DEVICE

def train(args):
    print(f"Training ExpID-Diff Diffusion model on device: {DEVICE}")
    
    # Initialize dataset and dataloader
    dataset = ExpressionDataset(size=256, num_synthetic_samples=100)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    
    # Initialize complete ExpID-Diff model
    model = ExpIDDiff().to(DEVICE)
    
    # Try to load pretrained autoencoder weights
    ae_ckpt = args.ae_ckpt
    if os.path.exists(ae_ckpt):
        print(f"Loading pretrained Autoencoder weights from {ae_ckpt}...")
        model.autoencoder.load_state_dict(torch.load(ae_ckpt, map_location=DEVICE))
    else:
        print(f"Warning: Pretrained Autoencoder weights not found at '{ae_ckpt}'. "
              f"Training with randomly initialized Autoencoder weights.")
        
    # Freeze Autoencoder to speed up training and stabilize latent representations
    for param in model.autoencoder.parameters():
        param.requires_grad = False
        
    # Get parameters that require gradients (source_encoder, unet, etc.)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=args.lr)
    
    os.makedirs("models/checkpoints/diffusion", exist_ok=True)
    best_loss = float("inf")
    
    model.train()
    for epoch in range(1, args.epochs + 1):
        epoch_loss = 0.0
        for batch in dataloader:
            x_target = batch["target"].to(DEVICE)
            x_source = batch["source"].to(DEVICE)
            face_embedding = batch["face_embedding"].to(DEVICE)
            expression = batch["expression"] # list of string expression names
            
            optimizer.zero_grad()
            loss = model(
                x_target=x_target,
                x_source=x_source,
                face_embedding=face_embedding,
                expression=expression
            )
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * x_target.size(0)
            
        epoch_loss /= len(dataset)
        print(f"Epoch {epoch}/{args.epochs} - Loss: {epoch_loss:.6f}")
        
        # Save best model
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            # Save the checkpoint containing all weights (including autoencoder)
            checkpoint_path = "models/checkpoints/expid_diff_best.pt"
            torch.save(model.state_dict(), checkpoint_path)
            
            # Also save to diffusion subfolder
            torch.save(model.unet.state_dict(), "models/checkpoints/diffusion/unet_best.pt")
            print(f"  --> Saved best custom model checkpoint to {checkpoint_path} with loss: {best_loss:.6f}")

    print("Diffusion model training complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ExpID-Diff Model")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for diffusion UNet/cond")
    parser.add_argument("--ae_ckpt", type=str, default="models/checkpoints/autoencoder/autoencoder_best.pt", help="Path to pre-trained Autoencoder checkpoint")
    args = parser.parse_args()
    
    train(args)
