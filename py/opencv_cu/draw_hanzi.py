import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def put_chinese_text(img, text, position, font_path, font_size, font_color):
    """
    在OpenCV图像上绘制中文文本。

    Args:
        img (np.array): OpenCV 图像 (BGR 格式).
        text (str): 要绘制的中文文本.
        position (tuple): 文本左上角的 (x, y) 坐标.
        font_path (str): 字体文件路径，例如 'NotoSansCJK-Bold(1).ttc'.
        font_size (int): 字体大小.
        font_color (tuple): 文本颜色 (BGR 格式，例如 (0, 0, 255) 为红色).
    """

    # 1. 转换为 PIL Image 对象 (注意：OpenCV默认是BGR，PIL默认是RGB)
    # 转换颜色空间：BGR -> RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)

    # 2. 创建 PIL Draw 对象
    draw = ImageDraw.Draw(img_pil)

    # 3. 加载字体
    try:
        font = ImageFont.truetype(font_path, font_size)
    except IOError:
        print(f"无法加载字体文件：{font_path}，请确保路径正确。")
        # 如果字体加载失败，尝试使用默认字体
        font = ImageFont.load_default()

    # 将 BGR 颜色转换为 RGB 格式供 PIL 使用
    # font_color 是 (B, G, R)，需要转换为 (R, G, B)
    rgb_color = (font_color[2], font_color[1], font_color[0])

    # 4. 绘制文本
    # PIL 的 puttext 接受 (x, y) 和 RGB 颜色
    draw.text(position, text, font=font, fill=rgb_color)

    # 5. 转换回 OpenCV 格式
    # 转换回 numpy 数组
    img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    return img_bgr


# --- 主程序示例 ---
if __name__ == '__main__':
    # 1. 创建一个空白的 OpenCV 图像 (500x500, 3 通道, 黑色背景)
    width, height = 800, 600
    image = np.zeros((height, width, 3), dtype=np.uint8)

    # 2. 定义文本、字体和颜色
    chinese_text = "249500111 黄嘉烨"
    font_file = 'NotoSansCJK-Bold(1).ttc'  # 确保这个文件在你的目录下
    font_size = 30
    text_position = (50, 50)
    text_color = (0, 255, 255)  # BGR: 蓝色=0, 绿色=255, 红色=255 (黄色)

    # 3. 调用函数绘制中文
    image_with_text = put_chinese_text(
        image,
        chinese_text,
        text_position,
        font_file,
        font_size,
        text_color
    )

    # 4. 显示结果
    cv2.imshow('Chinese Text Overlay', image_with_text)
    cv2.waitKey(0)
    cv2.destroyAllWindows()