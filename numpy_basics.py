import cv2
import numpy as np

img = cv2.imread("samples/images/test.jpg")

if img is None:
    print("Image not found!")
    exit()

# Image information
print("Shape:", img.shape)
print("Data type:", img.dtype)
print("First pixel:", img[0, 0])

# Create black image
black = np.zeros((300, 300, 3), dtype=np.uint8)

# Create white image
white = np.ones((300, 300, 3), dtype=np.uint8) * 255

cv2.imshow("Black Image", black)
cv2.imshow("White Image", white)

cv2.waitKey(0)
cv2.destroyAllWindows()