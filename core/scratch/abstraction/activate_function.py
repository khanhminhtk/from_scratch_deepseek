from abc import ABC, abstractmethod
from typing import Any

class IActivateFunction(ABC):
    @abstractmethod
    def __call__(self, X: Any) -> Any:
        pass
    
    @abstractmethod
    def forward(self, X: Any) -> Any:
        pass

    @abstractmethod
    def backward(self, grad_out: Any) -> Any:
        pass