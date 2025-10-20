import torch

x = torch.rand(5,5)
print(x)

y = x * torch.tensor(1)

z = x * torch.squeeze(torch.tensor(1))


print(y)
print(z)