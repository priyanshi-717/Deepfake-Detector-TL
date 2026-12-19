import torch

# Create tensor
a = torch.tensor([1, 2, 3, 4, 5])

print("Tensor:", a)

# Tensor type
print("Type:", type(a))

# Tensor shape
print("Shape:", a.shape)

# Data type
print("Data type:", a.dtype)

# Basic operations
print("Addition:", a + 10)
print("Multiplication:", a * 2)