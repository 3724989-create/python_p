import cv2
import  os

#全局配置
#确保XML文件路径正确9

FACE_CASCADE_PATH="haarcascade_frontalface_default.xml"
FACE_CASCADE=cv2.CascadeClassifier(FACE_CASCADE_PATH)

#如果加载失败，发出警告
if FACE_CASCADE.empty():
    print("警告，无法加载与分类器模型")

#————————通用图片处理函数——————————
def process_and_export_image(input_path,output_dir,x,y,width,height,detected_face_abs):
    img=cv2.imread(input_path,cv2.IMREAD_COLOR)
    if img is None:
        print(f"该路径下没有图像文件{input_path},请检查文件格式")
        return None
    try:
        #确保输出目录存在
        os.makedirs(output_dir,exist_ok=True)

        #裁剪图片
        #格式[y起始:y+height, x起始:x+width]
        cropped_img=img[y:y+height,x:x+width]

        if cropped_img.size==0 or cropped_img.shape[0]==0 or cropped_img.shape[1]==0:
            print("裁剪区域超过图片边界")
            return None
        #转换为灰度图
        gray_img=cv2.cvtColor(cropped_img,cv2.COLOR_BGR2GRAY)
        # --- 在裁剪后的灰度图上绘制人脸方框 ---

        print(f"DEBUG: detected_face_abs 类型: {type(detected_face_abs)}")

        #导出图片
        base_name=os.path.basename(input_path)
        name,ext=os.path.splitext(base_name)

        #定义输出文件名
        output_filename=f"{name}_face_crop_img{ext}"    #要有正确的扩展名
        output_full_path=os.path.join(output_dir,output_filename)


        cv2.imwrite(output_full_path,gray_img)
        print(f"✅ 成功处理并导出文件：{output_full_path}")

        return gray_img

    except Exception as e:
        print(f"发生位置错误：{e}")
        return None

def dynamic_crop_around_face(input_path,output_dir,padding_ratio=0.3):
    """
    检测人脸，并以人脸为中心，向外扩展一定比例后进行裁剪、灰度转换和导出。
    padding_ratio: 扩展比例 (例如 0.3 表示在人脸宽度/高度周围扩展 30% 的边距)
    """
    img=cv2.imread(input_path,cv2.IMREAD_COLOR)
    if img is None:
        print(f"错误，无法加载图片：{input_path}")
        return
    # 转换为灰度图
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    #执行人脸检测
    faces = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    if len(faces) == 0:
        print(f"❌ 未在 {input_path} 中检测到人脸，跳过裁剪。")
        return

    recognition_results=[]
    for (x, y, w, h) in faces:
        face_img = gray[y:y + h, x:x + w]

        # 调整尺寸以匹配训练时的尺寸 (假设训练时使用了 100x100)
        try:
            # 确保人脸区域有效，避免 cv2.resize 错误
            if w > 0 and h > 0:
                face_img_resized = cv2.resize(face_img, (100, 100))
            else:
                continue
        except cv2.error:
            continue  # 尺寸调整失败，跳过这个人脸

        # 进行预测
        label, confidence = RECOGNIZER.predict(face_img_resized)

        # 定义置信度阈值（需要根据您的模型进行调整，80 只是一个参考值）
        if confidence < 80:
            # 识别成功，从 NAMES 字典中获取名称
            name = NAMES.get(label, f"未知ID({label})")
        else:
            # 置信度过低，认为是陌生人
            name = NAMES.get(-1, "陌生人")

        recognition_results.append({
            "name": name,
            "confidence": confidence,
            "box": (x, y, w, h)  # 绝对坐标
        })

        print(f"识别结果：{name}, 置信度: {confidence:.2f}")



    x,y,w,h=faces[0]
    # 计算需要扩展的像素数 (基于人脸尺寸)
    pad_w = int(w * padding_ratio)
    pad_h = int(h * padding_ratio)

    # 获取图片原始尺寸
    H, W = img.shape[:2]

    # 新的起始点 (确保不小于 0)
    new_x = max(0, x - pad_w)
    new_y = max(0, y - pad_h)

    # 新的结束点 (确保不超过图片边界)
    end_x = min(W, x + w + pad_w)
    end_y = min(H, y + h + pad_h)

    #最终裁剪宽度和高度
    new_w=end_x-new_x
    new_h=end_y-new_y

    print(f"👍 检测到人脸，原始区域: ({x}, {y}, {w}, {h}) -> 动态裁剪区域: ({new_x}, {new_y}, {new_w}, {new_h})")



    # 4. 调用处理函数执行裁剪、灰度转换和导出
    return process_and_export_image(input_path, output_dir, new_x, new_y, new_w, new_h,faces)

#INPUT_FILE = os.path.join("trainning_data", "2_jin_zheng_xun", "image1.webp")        # 替换为您的输入图片名称
INPUT_FILE='photo.jpg'
OUTPUT_FOLDER = "processed_faces"
PADDING_RATIO = 0.35             # 裁剪边距比例 (35%)

# ----------------- 人脸识别全局配置 -----------------
RECOGNIZER_MODEL = 'face_recognizer_model.yml'
# 🌟 请根据您的训练数据（0_cheng_long, 1_gao_shi_zao_miao, 等）修改这个映射表！
NAMES = {
    0: "cheng_long",
    1: "gao_shi_zao_miao",
    2: "jing_zheng_en",
    3: "XQC",
    4: "huang_jia_ye",
    -1: "stranger" # 用于模型无法识别的情况
}

# 创建识别器实例并加载模型
RECOGNIZER = cv2.face.LBPHFaceRecognizer_create()
try:
    RECOGNIZER.read(RECOGNIZER_MODEL)
    print(f"✅ 成功加载人脸识别模型：{RECOGNIZER_MODEL}")
except cv2.error:
    print(f"⚠️ 警告：未找到模型文件 {RECOGNIZER_MODEL}，程序将只能进行检测和裁剪。")
# ------------------------------------------------
#摄像头识别
def start_camera_recognition():
    # 1. 打开摄像头
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("错误，摄像头无法打开")
        return

    print("开始识别，按 q 退出")

    while True:
        # 读取一帧
        ret, frame = cap.read()
        if not ret:
            break

        # 转化为灰度图用于识别
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 检测人脸
        faces = FACE_CASCADE.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(100, 100)
        )

        # 遍历检测到的所有人脸
        for (x, y, w, h) in faces:
            # 绘制绿色人脸框
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # 提取人脸区域
            face_roi = gray[y:y + h, x:x + w]

            try:
                # 调整尺寸并预测
                face_roi_resized = cv2.resize(face_roi, (100, 100))
                label, confidence = RECOGNIZER.predict(face_roi_resized)

                # 阈值判断 (LBPH算法下，置信度越低表示越匹配)
                if confidence < 100:
                    name = NAMES.get(label, f"ID:{label}")
                else:
                    name = NAMES.get(-1, "Stranger")

                # 在人脸框上方绘制文本
                display_text = f"{name} ({round(100 - confidence)}%)"
                cv2.putText(frame, display_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            except Exception as e:
                print(f"单张人脸识别处理出错: {e}")

        # --- 重要：以下代码必须在 for 循环外面，但在 while 循环里面 ---
        # 2. 显示处理后的视频流
        cv2.imshow('Real-time Face Recognition', frame)

        # 3. 检测退出键 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # --- 重要：以下代码必须在 while 循环完全结束后执行 ---
    # 4. 释放资源并关闭所有窗口
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    start_camera_recognition()