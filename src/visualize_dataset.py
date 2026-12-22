
import os
import random
import matplotlib.pyplot as plt
from PIL import Image

# Dataset folders
real_folder = "data/dataset/train/real"
fake_folder = "data/dataset/train/fake"

# Select one random image from each folder
real_image_name = random.choice(os.listdir(real_folder))
fake_image_name = random.choice(os.listdir(fake_folder))

# Load images
real_image = Image.open(
    os.path.join(real_folder, real_image_name)
)

fake_image = Image.open(
    os.path.join(fake_folder, fake_image_name)
)

# Display images side by side
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(real_image)
plt.title("Real Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(fake_image)
plt.title("Fake Image")
plt.axis("off")

plt.tight_layout()
plt.show()
