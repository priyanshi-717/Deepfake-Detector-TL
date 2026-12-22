
import torch
import torch.nn as nn

from preprocessing import preprocess_image


# ==========================================
# STEP 1: Define a Simple CNN Model
# ==========================================

class SimpleCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            # First Convolution Layer
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Second Convolution Layer
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Reduce feature map size
            nn.AdaptiveAvgPool2d((4, 4)),

            # Flatten features
            nn.Flatten(),

            # Final classification layer
            nn.Linear(32 * 4 * 4, 2)
        )

    def forward(self, image):
        output = self.network(image)
        return output


# ==========================================
# STEP 2: Create Model
# ==========================================

model = SimpleCNN()

print("CNN model created successfully!")


# ==========================================
# STEP 3: Define Loss Function and Optimizer
# ==========================================

loss_function = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print("Loss function:", loss_function)
print("Optimizer:", optimizer)


# ==========================================
# STEP 4: Load and Preprocess Image
# ==========================================

image_path = "data/test_images/Hayden.jpeg"

image = preprocess_image(image_path)

print("\nImage preprocessing completed!")
print("NumPy image shape:", image.shape)
print("Image data type:", image.dtype)


# ==========================================
# STEP 5: Convert Image into PyTorch Tensor
# ==========================================

image = torch.from_numpy(image)

# Convert HWC to CHW
image = image.permute(2, 0, 1)

# Add batch dimension
image = image.unsqueeze(0)

print("\nInput tensor shape:", image.shape)
print("Tensor data type:", image.dtype)


# ==========================================
# STEP 6: Pass Image through CNN
# ==========================================

output = model(image)

print("\nRaw output:", output)
print("Output shape:", output.shape)


# ==========================================
# STEP 7: Convert Raw Scores into Probabilities
# ==========================================

probabilities = torch.softmax(output, dim=1)

print("\nProbabilities:", probabilities)


# ==========================================
# STEP 8: Print Layer-by-Layer Output Shapes
# ==========================================

print("\nCNN Layer-by-Layer Output Shapes:")

x = image

for layer in model.network:
    x = layer(x)
    print(layer.__class__.__name__, "->", x.shape)


# ==========================================
# STEP 9: Perform One Demonstration Training Step
# ==========================================

# Sample label for demonstration only
# 0 = Real
# 1 = Fake

correct_label = torch.tensor([0])

# Clear previous gradients
optimizer.zero_grad()

# Forward pass
training_output = model(image)

# Calculate loss
loss = loss_function(training_output, correct_label)

# Calculate gradients
loss.backward()

# Update model weights
optimizer.step()

print("\nTraining Demonstration:")
print("Correct label:", correct_label.item())
print("Training loss:", loss.item())
print("One training step completed!")


# ==========================================
# STEP 10: Completion Message
# ==========================================

print("\nCNN test completed successfully!")

