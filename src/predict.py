import torch
from PIL import Image
from torchvision import transforms

from deepfake_model import model, device


# 1. Prepare image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


# 2. Load the cropped face
image = Image.open(
    "data/processed/image/face_1.jpg"
).convert("RGB")


# 3. Convert image into tensor
image_tensor = transform(image)

# Add batch dimension
image_tensor = image_tensor.unsqueeze(0)

# Move image to the same device as model
image_tensor = image_tensor.to(device)


# 4. Make prediction
with torch.no_grad():
    output = model(image_tensor)

    probabilities = torch.softmax(output, dim=1)
print("Raw model output:", output)
print("Predicted class:", torch.argmax(output, dim=1).item())

# 5. Get class scores
real_score = probabilities[0][0].item()
fake_score = probabilities[0][1].item()

prediction = "Fake" if fake_score > real_score else "Real"


# 6. Display result
print("Prediction:", prediction)
print(f"Real probability: {real_score * 100:.2f}%")
print(f"Fake probability: {fake_score * 100:.2f}%")