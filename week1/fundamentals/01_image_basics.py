import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from display_utils import show_image

import cv2
from pathlib import Path
image_path = Path(__file__).resolve().parent.parent / "sample_inputs" / "sample.jpg"
image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError("Could not load the image.")

# Display the image
show_image("Original Image", image)

print("Image type:", type(image))
print("Image shape:", image.shape)
print("Data type:", image.dtype)
print("Total values:", image.size)

height, width, channels = image.shape

print("Height:", height)
print("Width:", width)
print("Channels:", channels)

print("First pixel:", image[0, 0])
print("Minimum intensity:", image.min())
print("Maximum intensity:", image.max())


# Wait until a key is pressed
cv2.waitKey(0)

# Close all OpenCV windows
cv2.destroyAllWindows()
