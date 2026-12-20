import cv2

image = cv2.imread(r"C:\Users\anshi\OneDrive\Pictures\134333313116389411.jpg")
crop=image[500:3000, 500:2000]

cv2.imshow("cropped image",crop)
cv2.waitKey(0)
cv2.destroyAllWindows()