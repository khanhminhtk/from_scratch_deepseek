import os
from typing import Tuple

import torch
import torch.nn as nn

from core.scratch.layer.linear import Linear

class LinearWrapper(nn.Module):
    def __init__(self, custom_linear: Linear):
        super().__init__()
        self.linear = nn.Linear(
            custom_linear.weight.size(1),  
            custom_linear.weight.size(0),  
        )
        self.linear.weight.data = custom_linear.weight.clone()
        self.linear.bias.data = custom_linear.bias.clone()
    
    def forward(self, x):
        return self.linear(x)


def export_linear_to_onnx(
    custom_linear: Linear,
    output_path: str,
    input_shape: Tuple,
    opset_version: int = 11
):

    model = LinearWrapper(custom_linear)
    model.eval()
    
    dummy_input = torch.randn(*input_shape)
 
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    torch.onnx.export(
        model,                      
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_sizes'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"Exported model in: {output_path}")
    return output_path


if __name__ == "__main__":
    custom_linear = Linear(
        input_feature=5,
        output_feature=3,
        mean=0.0,
        std=1.0
    )
    
    output_path = export_linear_to_onnx(
        custom_linear,
        output_path="data/checkpoint/onnx/linear.onnx",
        input_shape=(1, 5)
    )
    
    print(f"File size: {os.path.getsize(output_path) / 1024:.2f} KB")