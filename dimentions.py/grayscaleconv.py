import cv2

image=cv2.imread(r"C:\Users\anshi\OneDrive\Pictures\134333313116389411.jpg")
gray= cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
cv2.imshow("here's theimage on screen", image)
cv2.imshow("here's the B&W image on screen", gray)
cv2.waitKey(0)
cv2.destroyAllWindows()
