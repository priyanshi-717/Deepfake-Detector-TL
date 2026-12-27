import cv2
import torch

#img = cv2.imread("data/photo.jpg")  
img = cv2.imread("data/ph1.jpg")        # loads as BGR
if img is None:
    raise SystemExit("Photo not found")
print("Shape (height, width, channels):", img.shape)

rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # convert to RGB
small = cv2.resize(img, (224, 224))         # resize
h, w = img.shape[:2]
crop = img[h//4: 3*h//4, w//4: 3*w//4]      # crop the middle

tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
print("Tensor shape (channels, height, width):", tensor.shape)


cv2.imshow("original", img)                 # imshow expects BGR
cv2.imshow("resized", small)
cv2.imshow("cropped", crop)
cv2.waitKey(0)                              # click an image, press a key
cv2.destroyAllWindows()