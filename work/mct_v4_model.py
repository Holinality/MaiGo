"""Small-data audio-conditioned planner + checker-supervised risk head.

Not a renamed V3 decoder. The phrase bank supplies exact geometry; this model
learns configuration profiles from audio/context/difficulty. Independent
MaiMuriDX remains authoritative at export regardless of predicted risk.
"""
import torch
from torch import nn


class PhrasePlanner(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(246,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.15),
                                     nn.Linear(256,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,16))
        self.risk = nn.Sequential(nn.Linear(28,96),nn.GELU(),nn.Dropout(.15),
                                  nn.Linear(96,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,1))

    def forward(self,x):
        return self.context(x)
