import cv2

abc = cv2.imread(r"C:\Users\anshi\OneDrive\Pictures\134333313116389411.jpg")

if abc is not None:
    h,w,c=abc.shape
    print(f"Image loaded\n Height: {h}\n width: {w}\ncolor channels{c}")

else:
   print("couldnt load the image")    