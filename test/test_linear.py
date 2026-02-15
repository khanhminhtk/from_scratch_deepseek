

from core.scratch.layer.linear import Linear

import torch.nn as nn
import torch

def test_forward(x: torch.Tensor) -> bool:
    linear_scratch = Linear(input_feature=3, output_feature=4, mean=0, std=1, device="cpu")
    linear_nn = nn.Linear(in_features=3, out_features=4)
    linear_nn.weight.data = linear_scratch.weight.data.clone()
    linear_nn.bias.data = linear_scratch.bias.data.clone()
    result_scratch = linear_scratch.forward(x)
    result_m = linear_nn.forward(x)
    assert torch.allclose(result_scratch, result_m, atol=1e-6), "Forward fallse"
    print("Forward pass")

def test_backward(x: torch.Tensor):
    linear_scratch = Linear(input_feature=3, output_feature=4, mean=0, std=1, device="cpu")
    linear_nn = nn.Linear(in_features=3, out_features=4)
    linear_nn.weight.data = linear_scratch.weight.data.clone()
    linear_nn.bias.data = linear_scratch.bias.data.clone()
    result_scratch = linear_scratch.forward(x)
    result_m = linear_nn.forward(x)
    grad_out = torch.randn_like(result_scratch)
    grad_out_scratch = linear_scratch.backward(grad_out)
    grad_out_nn = result_m.backward(grad_out)
    assert torch.allclose(linear_scratch.weight_grad.data.clone(), linear_nn.weight.grad, atol=1e-5), "Backward weight fallse"
    assert torch.allclose(linear_scratch.bias_grad.data.clone(), linear_nn.bias.grad, atol=1e-5), "Backward bias fallse"
    assert torch.allclose(grad_out_scratch, x.grad, atol=1e-5), "Backward gradient fallse"
    print("Backward pass")


if __name__ == "__main__":
    x = torch.randn(2, 3, requires_grad=True)
    test_forward(x)
    test_backward(x)