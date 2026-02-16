import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGlu(nn.Module):
    def __init__(self,  in_feature: int, hidden_feature: int, device:str = "cuda" if torch.cuda.is_available() else "cpu", bias = False):
        super().__init__()
        self.device = device
        self.gate_proj = nn.Linear(in_features=in_feature, out_features=hidden_feature, bias=bias)
        self.value_proj = nn.Linear(in_features=in_feature, out_features=hidden_feature, bias=bias)

    def forward(self, X:torch.Tensor) -> torch.Tensor:
        return self.value_proj.forward(X) * F.silu(self.gate_proj(X))