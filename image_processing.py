import cv2
import os

os.makedirs("outputs", exist_ok=True)

# Load image
img = cv2.imread("samples/images/test.jpg")

if img is None:
    print("Image not found!")
    exit()

# Display original dimensions
print("Original shape:", img.shape)
print("Height:", img.shape[0])
print("Width:", img.shape[1])
print("Channels:", img.shape[2])

# Display original image
cv2.imshow("Original Image", img)

# Convert BGR to RGB
rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Resize image
resized = cv2.resize(img, (224, 224))

cv2.imshow("Resized Image", resized)

# Crop image
height, width = img.shape[:2]

cropped = img[
    height//4:3*height//4,
    width//4:3*width//4
]

cv2.imshow("Cropped Image", cropped)

cv2.imwrite("outputs/resized.jpg", resized)
cv2.imwrite("outputs/cropped.jpg", cropped)

cv2.waitKey(0)
cv2.destroyAllWindows()