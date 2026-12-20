import cv2

xyz=cv2.imread(r"C:\Users\anshi\OneDrive\Pictures\134333313116389411.jpg")

success= cv2.imwrite("output.jpg", xyz)
if success==True:
   print("Image saved successfully")
else:
    print("image not saved")


    