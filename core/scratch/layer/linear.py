from typing import List, Dict

import torch

from core.scratch.abstraction.linear import ILinear

class Linear(ILinear):
    def __init__(self, input_feature, output_feature, mean, std, device = "cpu") -> None:
        super().__init__(input_feature, output_feature, mean, std, device)
        self.weight = self._init_weight(input_feature, output_feature, mean, std, device)
        self.bias = self._init_bias(output_feature, mean, std, device)
        self.weight_grad = torch.zeros_like(self.weight)
        self.bias_grad = torch.zeros_like(self.bias)
    
    def _init_weight(self, input_feature, output_feature, mean, std, device) -> torch.Tensor:
        return torch.normal(
            mean=mean,
            std=std,
            device=device,
            size=(output_feature, input_feature)  
        )
    
    def _init_bias(self, output_feature, mean, std, device) -> torch.Tensor:
        return torch.normal(
            mean=mean,
            std=std,
            device=device,
            size=(output_feature, )
        )
    
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        self._caches_x = X
        return X @ self.weight.T + self.bias
    
    def parameters(self) -> List[Dict[str, torch.Tensor]]:
        return [
            {"params": self.weight, "grad": self.weight_grad},
            {"params": self.bias, "grad": self.bias_grad}
        ]
    
    def zero_grad(self) -> None:
        self.bias_grad.zero_()
        self.weight_grad.zero_()

    def to(self, device: str) -> None:
        self.device = device
        self.weight = self.weight.to(device)
        self.bias = self.bias.to(device)
        self.weight_grad = self.weight_grad.to(device)
        self.bias_grad = self.bias_grad.to(device)

    def backward(self, grad_out: torch.Tensor) -> torch.Tensor:
        x = self._caches_x
        x_flatten = x.reshape(-1, x.size(-1))
        grad_out_flatten = grad_out.reshape(-1, grad_out.size(-1))
        self.bias_grad.copy_(grad_out_flatten.sum(0))
        self.weight_grad.copy_(grad_out_flatten.T @ x_flatten)
        return grad_out @ self.weight 