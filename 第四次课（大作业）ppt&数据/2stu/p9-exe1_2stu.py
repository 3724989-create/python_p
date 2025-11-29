import tkinter as tk
from tkinter import filedialog
import cv2
from PIL import Image, ImageTk
import numpy as np
import math
#from skimage.morphology import skeletonize
# 全局变量
cap = None
playing = False
current_frame = None
show_binary = False # False 代表显示原图，True 代表显示二值化图
rotation_angle=0

STEERING_WHEEL_ORIGINAL = None
STEERING_WHEEL_MASK = None
STEERING_WHEEL_SIZE = (640, 480) # 根据您的 GUI guide_label 尺寸调整


# ...

def open_video():
    """打开视频文件"""
    global cap, playing

    file_path = filedialog.askopenfilename(
        filetypes=[("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv")]
    )

    if file_path:
        if cap is not None:
            cap.release()

        cap = cv2.VideoCapture(file_path)
        if cap.isOpened():
            playing = True
            update_frame()#如果成功打开文件则调用update
        else:
            status_label.config(text="无法打开视频文件")

def white_area_detect(img):
    #1: 检测白色区域： result
    # 转换为HSV颜色空间
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # 定义白色的HSV范围
    # 主要关注低饱和度和高亮度
    lower_white = np.array([0, 0, 200])  # H: 0-180, S: 0-255, V: 0-255
    upper_white = np.array([180, 50, 255])
    # 创建掩码
    mask = cv2.inRange(hsv, lower_white, upper_white)
    # 可选：进行形态学操作以改善结果
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # 闭合操作，填充小孔
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)  # 开操作，去除小噪点
    # 将掩码应用于原图
    result = cv2.bitwise_and(img, img, mask=mask)
    result = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY) #转化为灰度图
    return result

def track_detect(img):
    #1: 检测白色区域： result
    # 转换为HSV颜色空间
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # 定义白色的HSV范围
    # 主要关注低饱和度和高亮度
    lower_white = np.array([0, 0, 200])  # H: 0-180, S: 0-255, V: 0-255
    upper_white = np.array([180, 50, 255])
    # 创建掩码
    mask = cv2.inRange(hsv, lower_white, upper_white)
    # 可选：进行形态学操作以改善结果
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # 闭合操作，填充小孔
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)  # 开操作，去除小噪点
    #返回的不再是灰度图而是二值化后的掩码
    # M=cv2.moments(mask)
    # #初始化质心
    # cX,cY=None,None
    # if M["m00"]!=0:
    #     cX=int(M["m10"]/M["m00"]) #得到平均x坐标
    #     cY= int(M["m01"] / M["m00"])  # 得到平均y坐标

    return mask

def toggle_display_mode():
    global  show_binary

    show_binary=not show_binary


def rotate_image(image, angle):
    """
    图像旋转
    angle: 旋转角度（度）
    """
    height, width = image.shape[:2]

    # 计算旋转中心
    center = (width // 2, height // 2)
    # 获取旋转矩阵
    M = cv2.getRotationMatrix2D(center, angle, 1.0)  # 根据中心点与角度，计算变换矩阵
    # 应用旋转
    rotated = cv2.warpAffine(image, M, (width, height), borderValue=(255,255,255))  # 参数1：变换矩阵
    return rotated

def update_frame():
    """更新视频帧"""
    global playing, current_frame,pan_img_rotated_tk,rotation_angle, w_current_frame

    wheel_image = cv2.imread('wheel.jpg', cv2.IMREAD_UNCHANGED) #文件路径不要有中文
    # 调整大小
    wheel_image = cv2.resize(wheel_image, STEERING_WHEEL_SIZE)

    if wheel_image is None:
        print("致命错误：无法加载方向盘图片，请修正路径！")
        return

    # 简化处理：如果您的图像是JPG (没有透明度)，我们只加载其BGR部分，并创建全白Mask
    STEERING_WHEEL_ORIGINAL = wheel_image[:, :, :3]

    # 创建一个与图像尺寸相同的全白Mask
    STEERING_WHEEL_MASK = np.full(STEERING_WHEEL_ORIGINAL.shape[:2], 255, dtype=np.uint8)

    if playing and cap is not None:
        ret, frame = cap.read()

        if ret:
            # 调整帧大小
            frame = cv2.resize(frame, (640, 480))
            height,width=frame.shape[:2]
            ###1： 白色区域
            #白色区域检测
            frame_white=white_area_detect(frame)
            # 转换颜色空间-显示白色区域
            if show_binary:
                frame = cv2.cvtColor(frame_white, cv2.COLOR_GRAY2RGB)

            ###2： 原图
            # # 转换颜色空间-显示原图
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            ###3：车道线
            white_mask=track_detect(frame)
            center_points=[]    #储存质点
            N_segments=7

            segment_height = height // N_segments
            roi_segments = []

            for i in range(N_segments):
                y_start = height - (i + 1) * segment_height
                y_end = height - i * segment_height

                # 确保最顶部的区域从 0 开始
                if i == N_segments - 1:
                    y_start = 0

                # 存储 ROI 的 (y_start, y_end)
                # 注意：切片操作是包含 y_start，不包含 y_end，所以顺序是 (y_start, y_end)
                roi_segments.append((y_start, y_end))

            # # 转换颜色空间-显示车道线检测: 自行定义track_detect(可在white_area_detect基础上扩展)，返回frame_track(叠加车道线的图像)，dx（距离图像中心的偏差）
            #frame_track,dx=track_detect(frame)

            for y_start,y_end in roi_segments:
                roi_mask = white_mask[y_start:y_end, 0:width]
                M = cv2.moments(roi_mask)

                if M["m00"] != 0:
                    # 计算质心在 ROI 内部的相对坐标
                    cX_relative = int(M["m10"] / M["m00"])
                    cY_relative = int(M["m01"] / M["m00"])

                    # 转换回整个图像的绝对坐标
                    cX_abs = cX_relative
                    cY_abs = cY_relative + y_start  # 加上 ROI 的起始 Y 坐标

                    center_points.append((cX_abs, cY_abs))
                # if len(center_points) >= 2:
                #     # 绘制连接线 (将所有点连接起来形成车道线)
                #     for i in range(len(center_points) - 1):
                #         pt1 = center_points[i]
                #         pt2 = center_points[i + 1]
                #         # 使用 cv2.line 在原图上绘制绿色线条
                #         cv2.line(frame, pt1, pt2, (255, 0, 0), 2)
                # # 4. 计算循迹偏差 (使用最近的区域进行控制)
                # # 使用最近的质心点 (center_points[0]) 进行偏差计算
                # closest_point_x = center_points[0][0]
                # image_center_x = width // 2
                # dx = closest_point_x - image_center_x
                # status_label.config(text=f"偏差距离(dx): {dx} 像素")
                # max_deviation = width // 2  # 最大偏差约为图像宽度的一半
                # max_angle = 25.0
                # # 线性映射公式： angle = -(dx / max_deviation) * max_angle
                # # 负号：如果 dx > 0 (车道线在右)，我们需要建议向左转 (负角度)
                # rotation_angle = -(dx / max_deviation) * max_angle
                # rotation_angle = max(-max_angle, min(max_angle, rotation_angle))

                #status_label.config(text=f"旋转角度(dx): {rotation_angle} 角度")
                # 2. 创建一个引导线图像 (例如，一条垂直的绿色线)
                # 创建一个纯黑色的背景图像，与视频帧同大小
                if len(center_points)>=3:
                    X_record=np.array([pt[0]for pt in center_points])
                    Y_record = np.array([pt[1] for pt in center_points])
                    coeffs = np.polyfit(Y_record, X_record, deg=10)
                    # 创建拟合多项式函数
                    # poly1d 创建一个多项式对象，可以直接传入 Y 坐标计算 X 坐标
                    poly_func = np.poly1d(coeffs)
                    #创建一系列Y坐标
                    y_plot=np.linspace(Y_record.min(),Y_record.max(),100)
                    #计算对应X坐标
                    x_plot=poly_func(y_plot)
                    #将拟合点转化为整数坐标并绘制
                    fit_points=np.int32(np.stack((x_plot,y_plot),axis=-1))
                    cv2.polylines(frame,[fit_points.reshape((-1,1,2))],False,(255, 0, 0), 3)
                    y_closest=Y_record.max()
                    x_closest_fit=int(poly_func(y_closest))
                    image_center_x=width//2
                    dx=x_closest_fit-image_center_x
                    status_label.config(text=f"偏差距离(dx): {dx} 像素")
                    max_deviation = width // 2  # 最大偏差约为图像宽度的一半
                    max_angle = 25.0
                    # 线性映射公式： angle = -(dx / max_deviation) * max_angle
                    # 负号：如果 dx > 0 (车道线在右)，我们需要建议向左转 (负角度)
                    rotation_angle = -(dx / max_deviation) * max_angle
                    rotation_angle = max(-max_angle, min(max_angle, rotation_angle))

            # x,y=track_detect(frame)
            # cv2.circle(frame,(x,y),5,(255,0,0),-1)
            #frame = cv2.cvtColor(frame_track, cv2.COLOR_BGR2RGB)
            w_frame = rotate_image(wheel_image, -rotation_angle)
            w_img = Image.fromarray(w_frame)
            w_current_frame = ImageTk.PhotoImage(image=w_img)   #必须引用全局变量
            w_video_label.config(image=w_current_frame)
            # 转换为PIL图像
            img = Image.fromarray(frame)

            # 转换为Tkinter图像
            current_frame = ImageTk.PhotoImage(image=img)

            # 更新Label
            video_label.config(image=current_frame)

            #w_video_label.config(image=w_img)
            # 计算延迟时间（基于FPS）
            fps = cap.get(cv2.CAP_PROP_FPS)
            delay = int(1000 / fps) if fps > 0 else 33

            # 安排下一帧更新
            root.after(delay, update_frame)
        else:
            # 视频结束，回到开头
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            update_frame()


def play_video():
    """开始播放"""
    global playing
    if cap is not None:
        playing = True
        update_frame()
        status_label.config(text="播放中")


def pause_video():
    """暂停播放"""
    global playing
    playing = False
    status_label.config(text="已暂停")


# 创建GUI
root = tk.Tk()
root.title("视觉循迹控制")
root.geometry("1000x600")

# 视频显示区域
video_label = tk.Label(root, text="请打开视频文件", bg="black", fg="white")
#video_label.pack(pady=10)
video_label.grid(row=0, column=0, padx=10, pady=15)

w_video_label = tk.Label(root, text="方向盘", bg="black", fg="white")
w_video_label.grid(row=0, column=2, padx=10, pady=15)

# 控制按钮框架
control_frame = tk.Frame(root)
control_frame.grid(row=1, column=0, padx=20, pady=15)

# 按钮
open_btn = tk.Button(control_frame, text="打开视频", command=open_video, width=10)
open_btn.pack(side=tk.LEFT, padx=5)
#command 表示运行的函数

play_btn = tk.Button(control_frame, text="播放", command=play_video, width=10)
play_btn.pack(side=tk.LEFT, padx=5)

pause_btn = tk.Button(control_frame, text="暂停", command=pause_video, width=10)
pause_btn.pack(side=tk.LEFT, padx=5)

toggle_btn=tk.Button(control_frame,text='转换',command=toggle_display_mode,width=10)
toggle_btn.pack(side=tk.LEFT, padx=5)

# 状态标签
status_label = tk.Label(control_frame, text="就绪")
status_label.pack(pady=5)

# 启动主循环
root.mainloop()

# 清理资源
if cap is not None:
    cap.release()
cv2.destroyAllWindows()