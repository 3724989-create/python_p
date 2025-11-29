import  cv2
import  math
import  numpy as np

def standard_hough_line_detection(image_path, canny_threshold1=50, canny_threshold2=150,hough_threshold=200, min_line_length=50, max_line_gap=10):
    # 读取图像
    img = cv2.imread(image_path)
    # 转换为灰度图
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 边缘检测：Canny是一种常见的边缘检测算法
    edges = cv2.Canny(gray, canny_threshold1, canny_threshold2, apertureSize=3)  # 标准Hough直线检测
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=hough_threshold) #得到的是数组
    # 创建结果图像
    result_img = img.copy()
    # 绘制检测到的直线
    if lines is not None:  # 如果有检测结果，None表示空
            for line in lines:
                rho, theta = line[0]
                a = np.cos(theta)
                b = np.sin(theta)
                x0 = a * rho
                y0 = b * rho
                # 计算直线上的两个点
                x1 = int(x0 + 1000 * (-b))
                y1 = int(y0 + 1000 * (a))
                x2 = int(x0 - 1000 * (-b))
                y2 = int(y0 - 1000 * (a))
                cv2.line(result_img, (x1, y1), (x2, y2), (0, 0, 255), 2)

    cv2.imshow('Image', result_img)

standard_hough_line_detection('line.bmp')

cv2.waitKey(0) #关闭窗口的处理
cv2.destroyAllWindows()
