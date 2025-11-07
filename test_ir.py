import torch
import torch.nn as nn
from torch.export import export

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 10)
    
    def forward(self, x):
        return self.fc(x + 1)

model = Model()
x = torch.randn(5, 10)

# Export creates a different IR format
exported = export(model, (x,))

print("=" * 60)
print("TORCH.EXPORT IR (ATen-level)")
print("=" * 60)
print(exported.graph_module.graph)

print("\n" + "=" * 60)
print("DIFFERENCES FROM FX TRACE IR")
print("=" * 60)
print("""
FX Trace IR:
- High-level operations (operator.add, torch.relu)
- Includes Python-level constructs
- Easy to transform
- Good for optimization passes

Export IR (ATen IR):
- Lower-level operations (aten.add.Tensor, aten.linear)
- More primitive/decomposed
- Stricter/more standardized
- Better for cross-platform deployment

Both are IRs, just at different levels!
""")