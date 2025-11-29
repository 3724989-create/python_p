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
            update_frame()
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
    result = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    return result

def update_frame():
    """更新视频帧"""
    global playing, current_frame,pan_img_rotated_tk

    if playing and cap is not None:
        ret, frame = cap.read()

        if ret:
            # 调整帧大小
            frame = cv2.resize(frame, (640, 480))

            ###1： 白色区域
            #白色区域检测
            frame_white=white_area_detect(frame)
            # 转换颜色空间-显示白色区域
            frame = cv2.cvtColor(frame_white, cv2.COLOR_BGR2RGB)

            ###2： 原图
            # # 转换颜色空间-显示原图
            # frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            ###3：车道线
            # # 转换颜色空间-显示车道线检测: 自行定义track_detect(可在white_area_detect基础上扩展)，返回frame_track(叠加车道线的图像)，dx（距离图像中心的偏差）
            #frame_track,dx=track_detect(frame)
            #frame = cv2.cvtColor(frame_track, cv2.COLOR_BGR2RGB)

            # 转换为PIL图像
            img = Image.fromarray(frame)
            # 转换为Tkinter图像
            current_frame = ImageTk.PhotoImage(image=img)
            # 更新Label
            video_label.config(image=current_frame)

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
root.geometry("700x600")

# 视频显示区域
video_label = tk.Label(root, text="请打开视频文件", bg="black", fg="white")
video_label.pack(pady=10)
video_label.grid(row=0, column=0, padx=20, pady=15)

# 控制按钮框架
control_frame = tk.Frame(root)
control_frame.grid(row=1, column=0, padx=20, pady=15)

# 按钮
open_btn = tk.Button(control_frame, text="打开视频", command=open_video, width=10)
open_btn.pack(side=tk.LEFT, padx=5)

play_btn = tk.Button(control_frame, text="播放", command=play_video, width=10)
play_btn.pack(side=tk.LEFT, padx=5)

pause_btn = tk.Button(control_frame, text="暂停", command=pause_video, width=10)
pause_btn.pack(side=tk.LEFT, padx=5)

# 状态标签
status_label = tk.Label(control_frame, text="就绪")
status_label.pack(pady=5)

# 启动主循环
root.mainloop()

# 清理资源
if cap is not None:
    cap.release()
cv2.destroyAllWindows()