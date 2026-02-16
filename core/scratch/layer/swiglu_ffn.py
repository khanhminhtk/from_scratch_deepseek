from typing import List, Dict

import torch

from core.scratch.layer.linear import Linear
from core.scratch.activate_function.silu import SiLu

class SwiGlu:
    def __init__(self, in_feature: int, hidden_feature: int, std: float, mean: float, device: str = "cpu"):
        self.device = device
        self.gate_proj = Linear(
            input_feature=in_feature, 
            output_feature=hidden_feature,
            std=std,
            mean=mean,
            device=device
        )
        self.activate_function = SiLu()
        self.value_proj = Linear(
            input_feature=in_feature, 
            output_feature=hidden_feature,
            std=std,
            mean=mean,
            device=device
        )
        self._cache_gate_activated = None
        self._cache_value_out = None

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        gate_logit = self.gate_proj.forward(X=X)
        gate_activate = self.activate_function(gate_logit)
        value_out = self.value_proj.forward(X=X)

        self._cache_gate_activated = gate_activate
        self._cache_value_out = value_out
        return gate_activate * value_out
    
    def backward(self, grad_out: torch.Tensor) -> torch.Tensor:
        gate = self._cache_gate_activated
        value = self._cache_value_out
        grad_gate_activate = grad_out * value
        grad_value_out = grad_out * gate
        grad_input_value_out = self.value_proj.backward(grad_value_out)
        grad_input_gate_activate = self.activate_function.backward(grad_gate_activate)
        grad_input_gate = self.gate_proj.backward(grad_input_gate_activate)

        return grad_input_gate + grad_input_value_out
    
    def parameters(self):
        return (self.gate_proj.parameters() + self.value_proj.parameters())
    
    def zero_grad(self):
        self.gate_proj.zero_grad()
        self.value_proj.zero_grad()


        