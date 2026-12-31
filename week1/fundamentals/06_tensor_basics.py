import torch
import numpy as np

# Scalar
scalar = torch.tensor(5)

# Vector
vector = torch.tensor([1, 2, 3])

# Matrix
matrix = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

print("Scalar:", scalar)
print("Scalar shape:", scalar.shape)
print("Scalar dimensions:", scalar.ndim)

print("\nVector:", vector)
print("Vector shape:", vector.shape)
print("Vector dimensions:", vector.ndim)

print("\nMatrix:", matrix)
print("Matrix shape:", matrix.shape)
print("Matrix dimensions:", matrix.ndim)

# Create a NumPy array
array = np.array([10, 20, 30])

# Convert NumPy array to PyTorch tensor
tensor = torch.from_numpy(array)

print("\nNumPy array:", array)
print("PyTorch tensor:", tensor)
print("Tensor data type:", tensor.dtype)

# Convert back to NumPy
converted_array = tensor.numpy()

print("Converted array:", converted_array)

# Check GPU availability
print("\nCUDA available:", torch.cuda.is_available())
