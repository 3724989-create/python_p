import tkinter as tk
from tkinter import messagebox
# 创建主窗口
root = tk.Tk()
#窗体的标题
root.title("我的第一个GUI程序")
#窗体的大小
root.geometry("400x300") # 窗口大小
# 启劢主循环（消息循环：用于后续的控件处理）
label = tk.Label(root, text="Hello, Tkinter!", font=("Arial", 16))
label.pack(pady=10)
label.pack(anchor='center')
# 按钮响应凼数
def on_button_click():
 label.config(text="按钮被点击了！")
 label.pack(anchor='ne')
 label.pack(pady=10)
# 添加按钮
button = tk.Button(root, text="点击我", command=on_button_click)
button.pack(pady=30)
tk.Label(root, text="用户名:").pack(pady=5)
# 单行输入框
entry = tk.Entry(root, width=30)
entry.pack(pady=5)

def show_input():
    username=entry.get()
    messagebox.showinfo("输入内容", f"用户名: {username}\n")

tk.Button(root, text="显示输入", command=show_input).pack(pady=10)

root.mainloop()
