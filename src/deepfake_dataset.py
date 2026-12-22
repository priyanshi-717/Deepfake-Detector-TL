
import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class DeepfakeDataset(Dataset):

    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.samples = []

        # Assign labels: Real = 0, Fake = 1
        classes = {
            "real": 0,
            "fake": 1
        }

        for class_name, label in classes.items():

            folder = os.path.join(root_dir, class_name)

            for filename in os.listdir(folder):

                if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    image_path = os.path.join(folder, filename)
                    self.samples.append((image_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image = Image.open(image_path).convert("RGB")
        image = image.resize((224, 224))

        image = np.array(image, dtype=np.float32) / 255.0

        image = torch.from_numpy(image)
        image = image.permute(2, 0, 1)

        return image, label
