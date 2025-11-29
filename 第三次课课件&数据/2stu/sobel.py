import  cv2
import  numpy as np
def sobel_edge_detection_color(image_path, threshold=100, blur_kernel=3,
display=True):
 # 读取彩色图像
 img = cv2.imread(image_path)
 # # 转换为RGB格式（用于显示）
 img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
 # 转换为灰度图像用于边缘检测
 gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# 计算x和y斱向的Sobel梯度
 sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3) # x斱向梯度
 sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3) # y斱向梯度
 # 计算梯度幅值
 gradient_magnitude = np.sqrt(sobelx ** 2 + sobely ** 2)
 # 归一化到0-255范围
 gradient_magnitude = np.uint8(255 * gradient_magnitude /
np.max(gradient_magnitude))
 # 应用阈值来获取二值边缘图像
 _, edges_binary = cv2.threshold(gradient_magnitude, threshold, 255,
cv2.THRESH_BINARY)
 # 将边缘叠加到原图上（可选）
 edges_colored = img_rgb.copy()
 edges_colored[edges_binary > 0] = [0, 0, 255] # 将边缘标记为红色
 cv2.imshow('Image', edges_colored)

sobel_edge_detection_color('edge.bmp')
#

cv2.waitKey(0) #关闭窗口的处理
cv2.destroyAllWindows()
