from abc import ABC, abstractmethod
from typing import Any, Tuple, Dict, List

class ILinear(ABC):
    @abstractmethod
    def __init__(self, input_feature: int, output_feature: int,  mean: float, std: float, device: str = "cpu"):
        pass

    @abstractmethod
    def forward(self, X: Any) -> Any:
        pass

    @abstractmethod
    def backward(self, grad_out: Any) -> Any:
        pass

    @abstractmethod
    def parameters(self) -> List[Dict[str, Any]]:
        pass

    @abstractmethod
    def zero_grad(self) -> None:
        pass

    @abstractmethod
    def to(self, device)-> None:
        pass

    
    