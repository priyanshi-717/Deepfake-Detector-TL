
import cv2

# 1. Read the image
image = cv2.imread("data/sample/image/face.jpg")

# 2. Check whether image was loaded
if image is None:
    print("Image not found!")
    exit()

# 3. Get image dimensions
print("Original image shape:", image.shape)

# 4. Resize the image
resized = cv2.resize(image, (224, 224))

# 5. Save the resized image
cv2.imwrite("data/sample/image/processed_face.jpg", resized)

print("Image processed successfully!")
