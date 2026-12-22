import cv2
import numpy as np


def load_image(image_path):
    """
    Load an image from the given path and convert it to RGB.
    """

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Could not load the image. Check the file path.")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    return image

def resize_image(image, size=(224, 224)):
    """
    Resize an RGB image to the required dimensions.
    """

    resized_image = cv2.resize(image, size)

    return resized_image

def normalize_image(image):
    """
    Convert pixel values from 0-255 to 0-1.
    """

    normalized_image = image.astype(np.float32) / 255.0

    return normalized_image

def preprocess_image(image_path):
    """
    Load, resize, and normalize an image for model processing.
    """

    image = load_image(image_path)
    image = resize_image(image)
    image = normalize_image(image)

    return image