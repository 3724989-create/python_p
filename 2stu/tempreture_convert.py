import tkinter as tk
from tkinter import messagebox

# 创建主窗口
root = tk.Tk()
#窗体的标题
root.title("温度单位转换工具")
#窗体的大小
root.geometry("400x300") # 窗口大小

# 创建标题标签
label = tk.Label(root, text="温度单位转换工具", font=("Arial", 16))
label.pack(pady=10)

# 创建摄氏温度输入部分
tk.Label(root, text="摄氏温度:").pack(pady=5)
celsius_entry = tk.Entry(root, width=30)
celsius_entry.pack(pady=5)

# 创建华氏温度显示部分
tk.Label(root, text="华氏温度:").pack(pady=5)
fahrenheit_label = tk.Label(root, text="", width=30, relief="sunken")
fahrenheit_label.pack(pady=5)

# 转换函数
def convert_temperature():
    try:
        celsius = float(celsius_entry.get())
        fahrenheit = (celsius * 9/5) + 32
        fahrenheit_label.config(text=f"{fahrenheit:.2f} °F")
    except ValueError:
        messagebox.showerror("输入错误", "请输入有效的数字")

# 清空函数
def clear_all():
    celsius_entry.delete(0, tk.END)
    fahrenheit_label.config(text="")

# 添加按钮
button_frame = tk.Frame(root)
button_frame.pack(pady=20)

convert_button = tk.Button(button_frame, text="转换", command=convert_temperature)
convert_button.pack(side=tk.LEFT, padx=10)

clear_button = tk.Button(button_frame, text="清空", command=clear_all)
clear_button.pack(side=tk.LEFT, padx=10)

root.mainloop()