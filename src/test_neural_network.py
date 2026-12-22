
import torch
import torch.nn as nn

# Create a simple neural network
class SimpleCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 224 * 224, 2)
        )

    def forward(self, image):
        output = self.network(image)
        return output


# Create our model
model = SimpleCNN()

# Load our image Tensor
from preprocessing import preprocess_image

image = preprocess_image("data/test_images/Hayden.jpeg")
image = torch.from_numpy(image)
image = image.permute(2, 0, 1)
image = image.unsqueeze(0)

# Pass image through the neural network
prediction = model(image)

print("Input shape:", image.shape)
print("Output shape:", prediction.shape)
print("Raw output:", prediction)

probabilities = torch.softmax(prediction, dim=1)
print("Probabilities:", probabilities)

# Suppose class 1 is Fake and class 0 is Real
correct_label = torch.tensor([1])

# Loss function
loss_function = nn.CrossEntropyLoss()

# Calculate the loss using raw model scores
loss = loss_function(prediction, correct_label)

print("Correct label:", correct_label.item())
print("Loss:", loss.item())

# Create an optimizer
optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

# Clear previous gradients
optimizer.zero_grad()

# Calculate gradients from the loss
loss.backward()

# Update the model weights
optimizer.step()

print("One training step completed!")
