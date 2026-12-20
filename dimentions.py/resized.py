import cv2

image=cv2.imread(r"C:\Users\anshi\OneDrive\Pictures\134333313116389411.jpg")
resized= cv2.resize(image,(600,600))

cv2.imshow("original image",image)
cv2.imshow("resized image",resized)
cv2.waitKey(0)
cv2.destroyAllWindows()
