import torch
import torch.nn as nn

from core.scratch.layer.swiglu_ffn import SwiGlu as SwiGluScratch
from core.torch_nn.swglu_ffn import SwiGlu as SwiGluTorchNN


def test_forward(x: torch.Tensor, in_features: int = 3, hidden_features: int = 4) -> bool:
    print("TEST FORWARD PASS")
    swiglu_scratch = SwiGluScratch(
        in_feature=in_features,
        hidden_feature=hidden_features,
        mean=0.0,
        std=1.0,
        device="cpu"
    )
    swiglu_nn = SwiGluTorchNN(
        in_feature=in_features,
        hidden_feature=hidden_features,
        device="cpu",
        bias=True
    )
    
    swiglu_nn.gate_proj.weight.data = swiglu_scratch.gate_proj.weight.clone()
    swiglu_nn.gate_proj.bias.data = swiglu_scratch.gate_proj.bias.clone()
    swiglu_nn.value_proj.weight.data = swiglu_scratch.value_proj.weight.clone()
    swiglu_nn.value_proj.bias.data = swiglu_scratch.value_proj.bias.clone()
    
    result_scratch = swiglu_scratch.forward(x)
    result_nn = swiglu_nn.forward(x)
    
    diff = torch.max(torch.abs(result_scratch - result_nn))
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {result_scratch.shape}")
    print(f"Max difference: {diff.item():.2e}")
    
    if diff < 1e-6:
        print("PASS: Forward outputs match!")
        return True
    else:
        print("FAIL: Forward outputs don't match!")
        print(f"Scratch output:\n{result_scratch}")
        print(f"Torch.nn output:\n{result_nn}")
        return False


def test_backward(x: torch.Tensor, in_features: int = 3, hidden_features: int = 4):
    print("TEST BACKWARD PASS")
    swiglu_scratch = SwiGluScratch(
        in_feature=in_features,
        hidden_feature=hidden_features,
        mean=0.0,
        std=1.0,
        device="cpu"
    )
    swiglu_nn = SwiGluTorchNN(
        in_feature=in_features,
        hidden_feature=hidden_features,
        device="cpu",
        bias=True
    )
    swiglu_nn.gate_proj.weight.data = swiglu_scratch.gate_proj.weight.clone()
    swiglu_nn.gate_proj.bias.data = swiglu_scratch.gate_proj.bias.clone()
    swiglu_nn.value_proj.weight.data = swiglu_scratch.value_proj.weight.clone()
    swiglu_nn.value_proj.bias.data = swiglu_scratch.value_proj.bias.clone()
    
    x_nn = x.clone().requires_grad_(True)
    result_scratch = swiglu_scratch.forward(x)
    result_nn = swiglu_nn.forward(x_nn)

    grad_out = torch.randn_like(result_scratch)

    grad_input_scratch = swiglu_scratch.backward(grad_out)

    result_nn.backward(grad_out)
    grad_input_nn = x_nn.grad

    diff_input = torch.max(torch.abs(grad_input_scratch - grad_input_nn))
    print(f"Max diff (input grad): {diff_input.item():.2e}")

    diff_gate_w = torch.max(torch.abs(
        swiglu_scratch.gate_proj.weight_grad - swiglu_nn.gate_proj.weight.grad
    ))
    print(f"Max diff (gate weight): {diff_gate_w.item():.2e}")

    diff_gate_b = torch.max(torch.abs(
        swiglu_scratch.gate_proj.bias_grad - swiglu_nn.gate_proj.bias.grad
    ))
    print(f"Max diff (gate bias): {diff_gate_b.item():.2e}")
    

    diff_value_w = torch.max(torch.abs(
        swiglu_scratch.value_proj.weight_grad - swiglu_nn.value_proj.weight.grad
    ))
    print(f"Max diff (value weight): {diff_value_w.item():.2e}")

    diff_value_b = torch.max(torch.abs(
        swiglu_scratch.value_proj.bias_grad - swiglu_nn.value_proj.bias.grad
    ))
    print(f"Max diff (value bias): {diff_value_b.item():.2e}")
    
    all_pass = all([
        diff_input < 1e-5,
        diff_gate_w < 1e-5,
        diff_gate_b < 1e-5,
        diff_value_w < 1e-5,
        diff_value_b < 1e-5
    ])
    
    if all_pass:
        print("PASS: All gradients match!")
    else:
        print("FAIL: Some gradients don't match!")
    
    return all_pass


def test_parameters():
    print("\n" + "="*70)
    print("TEST PARAMETERS METHOD")
    print("="*70)
    
    swiglu_scratch = SwiGluScratch(
        in_feature=3,
        hidden_feature=4,
        mean=0.0,
        std=1.0,
        device="cpu"
    )
    
    params = swiglu_scratch.parameters()
    
    print(f"Number of parameter groups: {len(params)}")
    print(f"Expected: 4 (gate_weight, gate_bias, value_weight, value_bias)")
    
    assert len(params) == 4, "Should have 4 parameter groups"
    
    for i, param_dict in enumerate(params):
        print(f"  [{i}] params shape: {param_dict['params'].shape}, "
              f"grad shape: {param_dict['grad'].shape}")
    
    print("PASS: Parameters method works correctly!")


def test_zero_grad():
    swiglu_scratch = SwiGluScratch(
        in_feature=3,
        hidden_feature=4,
        mean=0.0,
        std=1.0,
        device="cpu"
    )

    x = torch.randn(2, 3)
    out = swiglu_scratch.forward(x)
    grad_out = torch.ones_like(out)
    swiglu_scratch.backward(grad_out)

    assert torch.sum(torch.abs(swiglu_scratch.gate_proj.weight_grad)) > 0, "Gradient should not be zero"
    print("Before zero_grad: gradients exist")

    swiglu_scratch.zero_grad()
    assert torch.sum(torch.abs(swiglu_scratch.gate_proj.weight_grad)) == 0, "Gradient should be zero"
    assert torch.sum(torch.abs(swiglu_scratch.gate_proj.bias_grad)) == 0, "Gradient should be zero"
    assert torch.sum(torch.abs(swiglu_scratch.value_proj.weight_grad)) == 0, "Gradient should be zero"
    assert torch.sum(torch.abs(swiglu_scratch.value_proj.bias_grad)) == 0, "Gradient should be zero"
    
    print("After zero_grad: all gradients are zero")
    print("PASS: Zero_grad works correctly!")


def test_multidimensional_tensors():
    print("\n" + "="*70)
    print("TEST MULTIDIMENSIONAL TENSORS")
    print("="*70)
    
    in_features = 5
    hidden_features = 8
    
    test_cases = [
        ("2D [batch, features]", (4, in_features)),
        ("3D [batch, seq, features]", (2, 3, in_features)),
        ("4D [batch, heads, seq, features]", (2, 2, 3, in_features)),
    ]
    
    for name, shape in test_cases:
        print(f"\n{name}: {shape}")
        x = torch.randn(*shape)
        
        try:
            passed = test_forward(x, in_features, hidden_features)
            if passed:
                print(f"  ✓ {name} PASSED")
        except Exception as e:
            print(f"  ✗ {name} FAILED: {e}")


if __name__ == "__main__":
    x = torch.randn(2, 3)
    test_forward(x, in_features=3, hidden_features=4)
    test_backward(x, in_features=3, hidden_features=4)
    test_parameters()
    test_zero_grad()
    test_multidimensional_tensors()
    
    print("\n" + "="*70)
    print("ALL TESTS COMPLETED!")
    print("="*70)
