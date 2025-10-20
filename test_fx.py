import torch
import torch.nn as nn
import torch.fx as fx
import numpy

from typing import Optional, Dict, Tuple, List
from torch.nn import functional as F

class TanhAndCatEmbeddings(nn.Module):
    """
    This just put tanh and cat for embeddings into a module so that we can apply activation checkpointing on it
    in large batch size case we found we can save ~4GB from the tanh
    """

    def __init__(self) -> None:
        super().__init__()
        self.embedding_dim = 5

    def forward(
        self,
        sparse_arch_embedding: torch.Tensor,
        dense_embeddings: List[torch.Tensor],
        specialized_embeddings: List[torch.Tensor],
        embedding_projections: List[torch.Tensor],
        content_embeddings: List[torch.Tensor],
        user_embeddings: List[torch.Tensor],
        tanh: bool = True,
    ) -> torch.Tensor:
        # if tanh:
        #     sparse_arch_embedding = torch.tanh(sparse_arch_embedding)
        # batch_size = sparse_arch_embedding.size(0)
        # embedding_list = (
        #     [sparse_arch_embedding]
        #     + dense_embeddings
        #     + specialized_embeddings
        #     + embedding_projections
        #     + user_embeddings
        # )
        embedding_list = [sparse_arch_embedding]
        
        if content_embeddings is None:
            embedding_list += content_embeddings
            
        if not isinstance(content_embeddings, list):
            content_embeddings = [content_embeddings]
            
        # if sparse_arch_embedding.shape[0] == 3:
        #     embedding_list += content_embeddings

        input_embs = torch.cat(
            embedding_list,
            dim=1,
        ).view(2, -1, self.embedding_dim)
        return input_embs

# Example 1: Simple branching based on input tensor values
class BranchingModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Define two different paths
        # self.path_a_conv = nn.Conv2d(3, 16, 3, padding=1)
        # self.path_a_bn = nn.BatchNorm2d(16)
        
        # self.path_b_conv = nn.Conv2d(3, 16, 5, padding=2)
        # self.path_b_relu = nn.ReLU()
        
        # self.final_conv = nn.Conv2d(16, 32, 1)
        self.key = "abc"
    
    def forward(self, x:torch.Tensor, y, arch_masks: Optional[Dict[str, torch.Tensor]] = None):
        # Branch based on mean value of input
        # if x.mean() > 0:
        #     x = self.path_a_conv(x)
        #     x = self.path_a_bn(x)
        # else:
        # if x is None:
        #     x = y
            
        # y = y if y is not None else torch.zeros(1, 16, 32, 32)
        
        # x = self.path_b_conv(x)
        # x = self.path_b_relu(x)
        # x = x.reshape_as(y)
        
        # x = torch.where(x > 0, x, torch.zeros_like(x))
        # x = torch.zeros(1, 16, 32, 32) if y > 0 else 0
        # x = some_dict.get("key", torch.zeros(1, 16, 32, 32))
        if arch_masks is None:
            arch_masks = {}
        else:
            x = y
        if isinstance(y, list):
            x = y
        else:
            x = [y]
        
        # x = self.final_conv(x)
        return x
# Let's trace these models and see what happens
print("=" * 60)
print("EXAMPLE 1: Simple Branching Model")
print("=" * 60)

model1 = TanhAndCatEmbeddings()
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