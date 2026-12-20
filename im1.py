import cv2

abc = cv2.imread(r"C:\Users\anshi\OneDrive\Pictures\134333313116389411.jpg")

if  abc is not None:
    cv2.imshow("showing the image on screen",abc)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

else:

  print("image not uploaded successfully")
