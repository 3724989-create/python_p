import numpy as np
import cv2
#读取图像： imread
img = cv2.imread('image1.bmp')
# 显示图像
cv2.imshow('Image', img)

# img = cv2.imread('image2.bmp')
# img_channel0=img[:,:,0]
# img_channel1=img[:,:,1]
# img_channel2=img[:,:,2]

def detect_red_areas(image_path, red_th=180, green_th=180,
blue_th=80):
 # 读取图像
     img = cv2.imread(image_path)
     # 将BGR转换为RGB（用于显示）
     #img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
     # 获取图像尺寸
     height, width, _ = img.shape
     # 创建目标图像（单通道）
     target_img = np.zeros((height, width), dtype=np.uint8)
     # 逐像素检测红色区域
     #cv2.imshow('Image_RGB',img_rgb)
     for i in range(height):
         for j in range(width):
             # 获取BGR值（OpenCV默认是BGR顺序）
             b, g, r = img[i, j]
             # 检测红色条件：r > red_th, g < green_th, b < blue_th
             if r >red_th and g > green_th and b < blue_th:
                 target_img[i, j] = 255  # 目标像素点
             else:
                 target_img[i, j] = 0  # 背景像素点
     return  target_img




target_img=detect_red_areas(image_path='rgb_light.png')

cv2.imshow('Image', target_img)

cv2.waitKey(0) #关闭窗口的处理
cv2.destroyAllWindows()
