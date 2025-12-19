import numpy as np
import cv2
import tensorflow as tf
import os
from PIL import Image, ImageFont, ImageDraw

def paint_chinese_opencv(im, chinese, pos, color):
    try:
        img_PIL = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        try:
            font_paths = [
                'NotoSansCJK-Bold.ttc',
                'simhei.ttf',
                'msyh.ttc',
                'simsun.ttc'
            ]
            font = None
            for fp in font_paths:
                try:
                    font = ImageFont.truetype(fp, 25, encoding="utf-8")
                    break
                except:
                    continue
            if font is None:
                font = ImageFont.load_default()
        except:
            font = ImageFont.load_default()

        fillColor = color
        position = pos
        draw = ImageDraw.Draw(img_PIL)
        draw.text(position, chinese, fillColor, font=font)
        img = cv2.cvtColor(np.asarray(img_PIL), cv2.COLOR_RGB2BGR)
        return img
    except Exception as e:
        cv2.putText(im, chinese, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        return im


def get_angle(v1, v2):
    """计算两个向量的夹角（带方向，增加数值稳定性）"""
    try:
        # 避免除零错误
        norm_v1 = np.sqrt(np.sum(v1 * v1))
        norm_v2 = np.sqrt(np.sum(v2 * v2))
        if norm_v1 == 0 or norm_v2 == 0:
            return 0.0

        angle = np.dot(v1, v2) / (norm_v1 * norm_v2)
        # 限制arccos输入范围，避免数值误差导致NaN
        angle = np.clip(angle, -1.0, 1.0)
        angle = np.arccos(angle) / np.pi * 180  # 改用np.pi提高精度

        cross = v2[0] * v1[1] - v2[1] * v1[0]
        if cross < 0:
            angle = - angle
        return angle
    except Exception as e:
        print(f"计算角度出错: {e}")
        return 0.0
def get_pos(keypoints):
    """根据关键点计算动作类型"""
    try:
        keypoints = np.array(keypoints)
        # 校验关键点数量（PoseNet输出17个关键点）
        if len(keypoints) < 17:
            return "检测失败"

        # 计算右臂与水平方向的夹角
        v1 = keypoints[5] - keypoints[6]
        v2 = keypoints[8] - keypoints[6]
        angle_right_arm = get_angle(v1, v2)

        # 计算左臂与水平方向的夹角
        v1 = keypoints[7] - keypoints[5]
        v2 = keypoints[6] - keypoints[5]
        angle_left_arm = get_angle(v1, v2)

        # 计算右肘的夹角
        v1 = keypoints[6] - keypoints[8]
        v2 = keypoints[10] - keypoints[8]
        angle_right_elbow = get_angle(v1, v2)

        # 计算左肘的夹角
        v1 = keypoints[5] - keypoints[7]
        v2 = keypoints[9] - keypoints[7]
        angle_left_elbow = get_angle(v1, v2)

        str_pos = ""
        # 设计动作识别规则
        if angle_right_arm < 0 and angle_left_arm < 0:
            str_pos = "正常"
            if abs(angle_left_elbow) < 120 and abs(angle_right_elbow) < 120:
                str_pos = "叉腰"
        elif angle_right_arm < 0 and angle_left_arm > 0:
            str_pos = "抬左手"
        elif angle_right_arm > 0 and angle_left_arm < 0:
            str_pos = "抬右手"
        elif angle_right_arm > 0 and angle_left_arm > 0:
            str_pos = "抬双手"
            if abs(angle_left_elbow) < 120 and abs(angle_right_elbow) < 120:
                str_pos = "三角形"

        return str_pos
    except Exception as e:
        print(f"动作识别出错: {e}")
        return "识别失败"


if __name__ == "__main__":
    # 检测模型路径（请确保该文件存在于当前目录）
    file_model = "posenet_mobilenet_v1_100_257x257_multi_kpt_stripped.tflite"

    # 加载TFLite模型
    interpreter = tf.lite.Interpreter(model_path=file_model)
    interpreter.allocate_tensors()

    # 获取输入、输出的数据信息
    input_details = interpreter.get_input_details()
    print('input_details\n', input_details)
    output_details = interpreter.get_output_details()
    print('output_details', output_details)

    # 获取PosNet要求输入图像的高和宽
    height = input_details[0]['shape'][1]
    width = input_details[0]['shape'][2]

    # 初始化帧率计算
    frame_rate_calc = 1
    freq = cv2.getTickFrequency()

    cap = cv2.VideoCapture(0)
    # 设置摄像头分辨率（可选，提高识别效果）
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    while True:
        # 获取起始时间
        t1 = cv2.getTickCount()

        # 读取摄像头一帧图像
        success, img = cap.read()

            # 获取图像帧的尺寸
        imH, imW, _ = np.shape(img)

        # 适当缩放，降低计算量
        img = cv2.resize(img, (int(imW * 0.5), int(imH * 0.5)))

        # 重新获取缩放后的尺寸
        imH, imW, _ = np.shape(img)

        # BGR 转 RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 尺寸缩放适应PosNet网络输入要求
        img_resized = cv2.resize(img_rgb, (width, height))

        # 维度扩张适应网络输入要求
        input_data = np.expand_dims(img_resized, axis=0)

        # 尺度缩放 变为 -1~+1
        input_data = (np.float32(input_data) - 128.0) / 128.0

        # 数据输入网络
        interpreter.set_tensor(input_details[0]['index'], input_data)

        # 进行关键点检测
        interpreter.invoke()

        # 获取热力图
        hotmaps = interpreter.get_tensor(output_details[0]['index'])[0]

        # 获取偏移量
        offsets = interpreter.get_tensor(output_details[1]['index'])[0]

        # 获取热力图的宽、高以及关键点的数目
        h_output, w_output, n_KeyPoints = np.shape(hotmaps)

        # 存储关键点的具体位置
        keypoints = []
        # 关键点的置信度
        score = 0

        for i in range(n_KeyPoints):
            # 遍历每一张热力图
            hotmap = hotmaps[:, :, i]

            # 获取最大值和最大值的位置
            max_index = np.where(hotmap == np.max(hotmap))
            max_val = np.max(hotmap)

            # 处理max_index为空的情况
            if len(max_index[0]) == 0 or len(max_index[1]) == 0:
                keypoints.append([0, 0])
                continue

            # 获取y，x偏移量 前n_KeyPoints张图是y的偏移 后n_KeyPoints张图是x的偏移
            offset_y = offsets[max_index[0], max_index[1], i]
            offset_x = offsets[max_index[0], max_index[1], i + n_KeyPoints]

            # 计算在posnet输入图像中具体的坐标
            pos_y = max_index[0] / (h_output - 1) * height + offset_y
            pos_x = max_index[1] / (w_output - 1) * width + offset_x

            # 计算在源图像中的坐标
            pos_y = pos_y / (height - 1) * imH
            pos_x = pos_x / (width - 1) * imW

            # 取整获得keypoints的位置
            keypoints.append([int(round(pos_x[0])), int(round(pos_y[0]))])

            # 利用sigmoid函数计算每个点的置信度
            score = score + 1.0 / (1.0 + np.exp(-max_val))

        # 取平均得到最终的置信度
        score = score / n_KeyPoints if n_KeyPoints > 0 else 0
        str_pos = ""  # 初始化str_pos，避免未定义报错

        if score > 0.5 and len(keypoints) >= 17:
            # 标记关键点
            for point in keypoints:
                # 过滤越界的关键点
                if 0 <= point[0] < imW and 0 <= point[1] < imH:
                    cv2.circle(img, (point[0], point[1]), 5, (255, 255, 0), 5)

            # 画关节连接线
            # 左臂
            cv2.polylines(img, [np.array([keypoints[5], keypoints[7], keypoints[9]])], False, (0, 255, 0), 3)
            # 右臂
            cv2.polylines(img, [np.array([keypoints[6], keypoints[8], keypoints[10]])], False, (0, 0, 255), 3)
            # 左腿
            cv2.polylines(img, [np.array([keypoints[11], keypoints[13], keypoints[15]])], False, (0, 255, 0), 3)
            # 右腿
            cv2.polylines(img, [np.array([keypoints[12], keypoints[14], keypoints[16]])], False, (0, 255, 255), 3)
            # 身体部分
            cv2.polylines(img, [np.array([keypoints[5], keypoints[6], keypoints[12], keypoints[11], keypoints[5]])],
                          False, (255, 255, 0), 3)

            # 计算动作类型
            str_pos = get_pos(keypoints)
        else:
            str_pos = "未检测到人体"

        # 显示动作识别结果
        img = paint_chinese_opencv(img, f"动作：{str_pos}", (10, 10), (255, 0, 0))

        # 显示帧率和置信度
        cv2.putText(img, f'FPS: {frame_rate_calc:.2f} 置信度: {score:.2f}',
                    (imW - 300, imH - 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 0), 2, cv2.LINE_AA)

        # 显示结果窗口
        cv2.imshow('实时人体姿态识别', img)

        # 计算帧率
        t2 = cv2.getTickCount()
        time1 = (t2 - t1) / freq
        frame_rate_calc = 1 / time1

        # 按q键退出（注意是英文输入法）
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("用户按下q键，退出程序")
            break

    # 释放摄像头资源
    cap.release()
    # 关闭所有OpenCV窗口
    cv2.destroyAllWindows()