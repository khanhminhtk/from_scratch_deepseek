import torch

from core.scratch.abstraction.activate_function import IActivateFunction
from core.scratch.functional import sigmoid_op

class SiLu(IActivateFunction):
    def __init__(self):
        self._caches_out = None
        self._caches_sigmoid = None

    def forward(self, X: torch.Tensor):
        self._caches_sigmoid = sigmoid_op(X)
        self._caches_out = X * self._caches_sigmoid
        return self._caches_out
    
    def __call__(self, X):
        return self.forward(X)
    
    def backward(self, grad_out: torch.Tensor) -> torch.Tensor:
        grad_silu = self._caches_sigmoid + self._caches_out*(1-self._caches_sigmoid)
        return grad_out * grad_silu
        