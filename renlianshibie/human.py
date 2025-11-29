import cv2

face_cascade_path='haarcascade_frontalface_default.xml'
face_cascade=cv2.CascadeClassifier(face_cascade_path)

#1读取图像
img=cv2.imread('brother.jpg')
if img is None:
    print("无法加载图片")
    exit()

#转化为灰度图
gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

#执行人脸检测
#detectMultiscale返回一个列表，其中包含人脸检测的矩形框
faces=face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,    #每一次图像的缩小比例
    minNeighbors=5,     #匹配成功的最小次数
    minSize=(30,30)     #人脸的最小尺寸
)

#在原图上控制矩形框
for(x,y,w,h)in faces:
    #绘制蓝色矩形框
    cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)

#显示结果
cv2.imshow('Face Detection Result', img)
cv2.waitKey(0)
cv2.destroyAllWindows()
