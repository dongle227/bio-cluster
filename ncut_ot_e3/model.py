"""Reconstruction-only adaptation of the project's fixed Autoencoder."""
import torch
from torch import nn
from torch.nn import functional as F


class Autoencoder(nn.Module):
    def __init__(self, genes, heterophily):
        super().__init__()
        self.enc1 = nn.Linear(genes, 128, bias=False)
        self.enc2 = nn.Linear(128, 30, bias=False)
        self.dec1 = nn.Linear(30, 128, bias=False)
        self.dec2 = nn.Linear(128, genes, bias=False)
        self.different = nn.Linear(128, 128, bias=False)
        self.heterophily = heterophily
        # Preserve the original initializer and its random draw order in both modes.
        for layer in (self.enc1, self.enc2, self.dec1, self.dec2):
            nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(self.different.weight)
        self.different.requires_grad_(heterophily)

    def forward(self, x, b, bt, positive, empty, negative):
        hidden = F.elu(self.enc1(x))
        gene = torch.sparse.mm(bt, hidden - hidden.mean(0, keepdim=True))
        molecular = hidden + 0.2 * torch.sparse.mm(b, gene)
        same = torch.sparse.mm(positive, molecular)
        same = torch.where(empty, molecular, same)
        fused = 0.05 * molecular + 0.95 * same
        if self.heterophily:
            fused = fused + 0.1 * self.different(torch.sparse.mm(negative, molecular))
        z = self.enc2(fused)
        return z, self.dec2(F.elu(self.dec1(z)))
