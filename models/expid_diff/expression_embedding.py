import torch
import torch.nn as nn
from utils.config import EXPRESSIONS

# Map expression names to indices based on order in config.py
EXPRESSION_MAP = {expr: i for i, expr in enumerate(EXPRESSIONS)}

class ExpressionEmbedding(nn.Module):
    def __init__(self, num_expressions=7, embedding_dim=256):
        super().__init__()
        self.embedding = nn.Embedding(num_expressions, embedding_dim)

    def forward(self, x):
        """
        Args:
            x: tensor of indices [B] or string expression labels (will be converted if needed)
        Returns:
            embedding: tensor [B, embedding_dim]
        """
        # If input is a list/tuple of strings or tensor of strings (in custom code)
        if isinstance(x, (list, tuple)):
            device = self.embedding.weight.device
            indices = [EXPRESSION_MAP.get(expr.lower().strip(), 6) for expr in x]
            x = torch.tensor(indices, dtype=torch.long, device=device)
        elif not isinstance(x, torch.Tensor):
            raise ValueError("Input must be a PyTorch Tensor or a list of expression strings")
            
        return self.embedding(x)
