import os
import argparse
import torch
from torch.utils.data import DataLoader

from training.dataset import ExpressionDataset
from training.losses import autoencoder_loss
from models.expid_diff.autoencoder import Autoencoder
from utils.config import DEVICE

def train(args):
    print(f"Training Autoencoder on device: {DEVICE}")
    
    # Initialize dataset and dataloader
    dataset = ExpressionDataset(size=256, num_synthetic_samples=100)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    
    # Initialize autoencoder model
    model = Autoencoder().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    os.makedirs("models/checkpoints/autoencoder", exist_ok=True)
    best_loss = float("inf")
    
    model.train()
    for epoch in range(1, args.epochs + 1):
        epoch_loss = 0.0
        for batch in dataloader:
            # We train the autoencoder to reconstruct target images
            x = batch["target"].to(DEVICE)
            
            optimizer.zero_grad()
            recon_x = model(x)
            loss = autoencoder_loss(recon_x, x, l1_weight=args.l1_weight)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * x.size(0)
            
        epoch_loss /= len(dataset)
        print(f"Epoch {epoch}/{args.epochs} - Loss: {epoch_loss:.6f}")
        
        # Save best model
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            checkpoint_path = "models/checkpoints/autoencoder/autoencoder_best.pt"
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  --> Saved best autoencoder checkpoint to {checkpoint_path} with loss: {best_loss:.6f}")

    print("Autoencoder training complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ExpID-Diff Autoencoder")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--l1_weight", type=float, default=0.5, help="Weight for L1 reconstruction loss")
    args = parser.parse_args()
    
    train(args)
