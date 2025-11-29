import  cv2
import  os

def process_and_export_image(input_path,output_dir,x,y,width,height):
    """
        加载图片，裁剪指定区域，转换为灰度图，并导出。

        Args:
            input_path (str): 输入图片文件的完整路径。
            output_dir (str): 导出灰度图的文件夹路径。
            x (int): 裁剪区域左上角的 X 坐标。
            y (int): 裁剪区域左上角的 Y 坐标。
            width (int): 裁剪区域的宽度。
            height (int): 裁剪区域的高度。
        """
    img = cv2.imread(input_path, cv2.IMREAD_COLOR)
    try:
        if img is None:
            print(f"error: can not load picture {input_path},please check again")
            return
        #确保输出目录存在
        os.makedirs(output_dir,exist_ok=True)

        #裁剪图片
        cropped_img=img[y:y+height,x:x+width]
        if cropped_img.size==0:
            print("error,over or none")
            return
        #转化为灰度图
        gray_img=cv2.cvtColor(cropped_img,cv2.COLOR_BGR2GRAY)
        #导出图片
        #提取原文件名和扩展名
        base_name=os.path.basename(input_path)
        name,ext=os.path.splitext(base_name)

        #定义输出文件名
        output_filename=f"{name}_gra_crapped_{ext}"
        output_path=os.path.join(output_dir,output_filename)

        cv2.imwrite(output_path,gray_img)
        print(f"✅ 成功处理并导出文件：{output_path}")
    except Exception as e:
        print(f"处理图片时发生未知错误：{e}")
input_file="cat.bmp"
output_folder="processed_img"

crop_x=50
crop_y=100
crop_width=200
crop_height=150

process_and_export_image(input_file,output_folder,crop_x,crop_y,crop_width,crop_height)
