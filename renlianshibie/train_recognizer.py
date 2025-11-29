import cv2
import numpy as np
import os
from PIL import Image  # 需要安装 pillow: pip install pillow

# ----------------- 配置和常量 -----------------
# 🌟 请将此路径设置为您的训练数据文件夹的路径！
DATA_DIR = 'trainning_data'
MODEL_FILE = 'face_recognizer_model.yml'
# 确保 haarcascade 文件可用
FACE_CASCADE_PATH = 'haarcascade_frontalface_default.xml'
FACE_CASCADE = cv2.CascadeClassifier(FACE_CASCADE_PATH)
# 训练时统一调整人脸尺寸 (必须与识别时的尺寸一致)
FACE_SIZE = (100, 100)


# ----------------------------------------

def get_images_and_labels(data_dir):
    """
    遍历训练数据文件夹，加载图片，并提取人脸区域和标签ID。
    """
    print(f"扫描目录: {data_dir} ...")

    # 查找所有图片文件，排除隐藏文件和非图片格式
    image_paths = []
    for root, dirs, files in os.walk(data_dir):
        for f in files:
            if f.lower().endswith(('.jpg', '.png', '.jpeg','.webp')):
                image_paths.append(os.path.join(root, f))

    faces = []
    labels = []
    label_counts = {}

    if not FACE_CASCADE.empty():
        for image_path in image_paths:

            current_image_faces_detected = 0
            try:
                # 1. 从文件名或路径中提取标签ID (我们使用文件夹名前缀)
                # 假设文件夹名为 '0_xiaoli'，标签ID为 0
                folder_name = os.path.basename(os.path.dirname(image_path))
                label_id = int(folder_name.split('_')[0])

                # 2. 加载图像并转换为灰度图
                # 使用 PIL 确保兼容性，并转换为 NumPy 数组
                img_pil = Image.open(image_path).convert('L')
                img_np = np.array(img_pil, 'uint8')

                # 3. 检测人脸
                # detectMultiScale 最好在灰度图上运行
                detected_faces = FACE_CASCADE.detectMultiScale(
                    img_np,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(30, 30)
                )

                if len(detected_faces) == 0:
                    # 🌟 优化：打印哪些图片没有人脸
                    print(f"  [跳过] 未在 {image_path} 中检测到人脸。")
                    continue

                # 🌟 优化：打印一张图片检测到的人脸数量
                print(f"  [检测到] {len(detected_faces)} 张人脸于 {image_path}")

                if len(detected_faces) == 0:
                    # print(f"未检测到人脸: {image_path}")
                    continue

                for (x, y, w, h) in detected_faces:
                    # 4. 裁剪人脸区域
                    face_img = img_np[y:y + h, x:x + w]

                    # 🌟 修正点 A: 检查裁剪后的图像是否有效
                    if face_img.size == 0 or w == 0 or h == 0:
                        print(f"  [跳过] 裁剪区域无效 (w={w}, h={h})：{image_path}")
                        continue

                    # 5. 调整人脸区域大小到统一尺寸
                    try:
                        face_img_resized = cv2.resize(face_img, FACE_SIZE, interpolation=cv2.INTER_LINEAR)
                    except cv2.error as cv_err:
                        # 🌟 修正点 B: 捕捉 cv2 的特定错误
                        print(f"  [跳过] 调整尺寸失败 ({cv_err})：{image_path}")
                        continue

                    faces.append(face_img_resized)
                    labels.append(label_id)
                    # 🌟 更新计数器
                    label_counts[label_id] += 1
                    current_image_faces_detected +=1

                    print(f"  [处理] {image_path}: 成功提取 {current_image_faces_detected} 张人脸。")

            except Exception as e:
                print(f"处理文件 {image_path} 时发生错误：{e.__class__.__name__}: {e}")
                continue
    else:
        print("❌ 错误：Haar 级联分类器未加载，无法检测人脸。")
    print("\n--- 训练数据最终统计 ---")

    # 获取标签名（如果需要，可以从 NAMES 字典中获取）
    # 由于我们不知道您的 NAMES 字典，这里直接使用数字 ID

    missing_labels = []
    for label_id, count in label_counts.items():
        if count < 2:
            missing_labels.append(label_id)
            print(f"⚠️ 标签 ID {label_id} (来自文件夹 {label_id}_...): 仅检测到 {count} 张合格人脸！")
        else:
            print(f"✅ 标签 ID {label_id}: 检测到 {count} 张合格人脸。")

    if missing_labels:
        print("\n请为上述 ID 至少增加 1 张合格的人脸图片！")

    print("------------------------\n")


    return faces, np.array(labels)


def train_model():
    # 确保 cv2.face 模块存在
    if not hasattr(cv2, 'face'):
        print("❌ 错误：cv2.face 模块不可用。请确保已安装 opencv-contrib-python。")
        return

    print("--- 启动人脸识别模型训练 ---")

    # 获取数据
    faces, labels = get_images_and_labels(DATA_DIR)

    if len(labels) == 0:
        print("❌ 错误：未检测到任何用于训练的人脸。请检查您的数据文件夹、命名和图片质量。")
        return

    # 创建 LBPH 识别器
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    # 交叉验证：确保每个标签至少有两个样本，否则训练会失败
    unique_labels = np.unique(labels)
    if any(np.sum(labels == label) < 2 for label in unique_labels):
        print("❌ 错误：每个标签（人物）至少需要 2 张检测到的人脸图片才能进行训练！")
        return

    print(f"✅ 检测到 {len(labels)} 张有效人脸用于训练，共 {len(unique_labels)} 个身份。")
    print(f"模型将保存到: {MODEL_FILE}")
    print("开始训练模型... (这可能需要一些时间)")

    # 训练模型
    recognizer.train(faces, labels)

    # 保存训练好的模型
    recognizer.write(MODEL_FILE)
    print(f"✅ 模型训练完成，已成功保存到 {MODEL_FILE}")


if __name__ == '__main__':
    # 确保安装了 PIL (Pillow) 库
    try:
        from PIL import Image
    except ImportError:
        print("❌ 错误：未找到 Pillow 库。请运行 'pip install pillow' 进行安装。")
    else:
        train_model()