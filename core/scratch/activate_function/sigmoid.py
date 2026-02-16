import torch

from core.scratch.abstraction.activate_function import IActivateFunction
from core.scratch.functional import sigmoid_op

class Sigmoid(IActivateFunction):
    def __init__(self):
        self._cache_out = None

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        self._cache_out = sigmoid_op(X=X)
        return self._cache_out
    
    def __call__(self, X):
        return self.forward(X)

    def backward(self, grad_out: torch.Tensor) -> torch.Tensor:
        sigmoid_grad = self._cache_out * (1.0 - self._cache_out)
        return grad_out * sigmoid_grad