
import cv2
# ----------------- 人脸识别全局配置 -----------------
RECOGNIZER_MODEL = 'face_recognizer_model.yml'
# 🌟 请根据您的训练数据（0_cheng_long, 1_gao_shi_zao_miao, 等）修改这个映射表！
NAMES = {
    0: "成龙",
    1: "高世早苗",
    2: "金正恩",
    3: "XQC",
    -1: "陌生人" # 用于模型无法识别的情况
}

# 创建识别器实例并加载模型
RECOGNIZER = cv2.face.LBPHFaceRecognizer_create()
try:
    RECOGNIZER.read(RECOGNIZER_MODEL)
    print(f"✅ 成功加载人脸识别模型：{RECOGNIZER_MODEL}")
except cv2.error:
    print(f"⚠️ 警告：未找到模型文件 {RECOGNIZER_MODEL}，程序将只能进行检测和裁剪。")
# ------------------------------------------------