import torch

def sigmoid_op(X: torch.Tensor) -> torch.Tensor:
    return 1 / (1+torch.exp(-X))