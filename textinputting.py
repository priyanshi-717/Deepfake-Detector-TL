import cv2

abc = cv2.imread(r"C:\Users\anshi\OneDrive\Pictures\134333313116389411.jpg")

text=cv2.putText(abc,"HEYY THERE",(200,200),cv2.FONT_HERSHEY_SIMPLEX,2,(255,0,0),2)
cv2.imshow("line drawn successfully",text)
cv2.waitKey(0)
cv2.destroyAllWindows()
cv2.imwrite("textwrittenonimage.jpg",text)