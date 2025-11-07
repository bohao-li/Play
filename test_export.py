import torch
import torch.nn as nn
from torch.fx import symbolic_trace
from torch.export import export

# Step 1: Define a simple PyTorch module
class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(32, 10)
    
    def forward(self, x, y, bool_flag):
        if bool_flag:
            x = x + 1
            
        if x.shape[0] == 1:
            x = x + 1
            
        if x.mean() > 1:
            x = x + 1
            
        if y is not None:
            x = x + y
        
        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

# Step 2: Create model instance
model = SimpleModel()
model.eval()

# Step 3: Create example input
example_input = torch.randn(1, 3, 224, 224)
example_y = torch.randn(1, 3, 224, 224)


# Step 4: FX Trace
print("=" * 50)
print("FX TRACE")
print("=" * 50)
traced_model = symbolic_trace(model, concrete_args=(example_input, None, True))
print("\nTraced Graph:")
print(traced_model.graph)

# BUT the model ignores your input!
output1 = traced_model(torch.randn(1, 3, 224, 224), example_y, True)
output2 = traced_model(torch.zeros(1, 3, 224, 224), example_y, True)  # Different input
output3 = traced_model(torch.ones(1, 3, 224, 224), example_y, True)   # Different input

print(torch.allclose(output1, output2))  # True - all outputs identical!
print(torch.allclose(output2, output3))  # True - because input is ignored!

# # Test the traced model
# with torch.no_grad():
#     output_traced = traced_model(example_input)
#     print(f"\nTraced model output shape: {output_traced.shape}")

# # Step 5: Export
# print("\n" + "=" * 50)
# print("TORCH EXPORT")
# print("=" * 50)

# # torch.export requires dynamic shapes specification
# exported_program = export(model, (example_input, True, {"key": 1}))

# print("\nExported Program:")
# print(exported_program)

# # You can also see the exported graph
# print("\nExported Graph Module:")
# print(exported_program.graph_module)

# # Test the exported model
# with torch.no_grad():
#     output_exported = exported_program.module()(example_input, True)
#     print(f"\nExported model output shape: {output_exported.shape}")

# # Verify outputs match
# print("\n" + "=" * 50)
# print("VERIFICATION")
# print("=" * 50)
# with torch.no_grad():
#     output_original = model(example_input, True)
#     print(f"Original output shape: {output_original.shape}")
#     # print(f"Outputs match (traced): {torch.allclose(output_original, output_traced, atol=1e-5)}")
#     print(f"Outputs match (exported): {torch.allclose(output_original, output_exported, atol=1e-5)}")