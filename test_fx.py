import torch
import torch.nn as nn
import torch.fx as fx
import numpy

from typing import Optional, Dict, Tuple, List
from torch.nn import functional as F

class BranchingModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Define two different paths
        # NOTE: Both paths must be computed when using torch.where for operational branching
        self.path_a_conv = nn.Conv2d(3, 16, 3, padding=1)
        self.path_b_conv = nn.Conv2d(3, 16, 5, padding=2)
        
        # Original placeholder
        self.key = "abc"
    
    def forward(self, x: torch.Tensor, y: torch.Tensor, z, bool_flag: bool, arch_masks: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        
        if x is None:
            raise ValueError("Input 'x' cannot be None for torch.where example.")

        # 1. Compute both branches unconditionally
        # In a torch.where operational selection scenario, this is often necessary.
        output_a = self.path_a_conv(x)
        output_b = self.path_b_conv(x)

        # 2. Define the scalar condition
        # This decides which path's output to select.
        scalar_condition = x.mean() > 0.0
        
        # 3. Create a boolean mask for torch.where
        # The scalar condition must be expanded to a tensor of the same size as the outputs.
        # This converts the single boolean value into a tensor mask where:
        # - All elements are True if Path A should be selected.
        # - All elements are False if Path B should be selected.
        condition_mask = torch.full_like(output_a, bool_flag, dtype=torch.bool)

        # 4. Call torch.where
        # If condition_mask is True (element-wise), select from output_a.
        # If condition_mask is False (element-wise), select from output_b.
        final_output = torch.where(
            condition_mask,
            output_a,  # value if condition is True (x.mean() > 0)
            output_b   # value if condition is False (x.mean() <= 0)
        )
        
        return final_output
    

# Let's trace these models and see what happens
print("=" * 60)
print("EXAMPLE 1: Simple Branching Model")
print("=" * 60)

model1 = BranchingModel()
model1.eval()

# Create dummy inputs
dummy_input_positive = torch.randn(1, 3, 32, 32) + 1  # Mean > 0
dummy_input_negative = torch.randn(1, 3, 32, 32) - 1  # Mean < 0

try:
    traced1_positive = fx.symbolic_trace(model1)
    print("\nGraph structure:")
    print(traced1_positive.graph)
    print("\nGenerated code:")
    print(traced1_positive.code)
    
    script = torch.jit.script(model1)
    print("Generated  script")
    print(script.code)
except Exception as e:
    print(f"Error during tracing: {e}")

print("\n" + "=" * 60)
print("EXAMPLE 2: Using torch.fx.experimental.proxy_tensor")
print("=" * 60)