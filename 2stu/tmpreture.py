import  csv
from cProfile import label

import  matplotlib.pyplot as plt
import  numpy as np

filename="sitka_weather_07-2014.csv"

with open(filename) as f:
    reader=csv.reader(f)
    header_now=next(reader)
    highs_list=[]#创建空list
    low_list=[]
    for row in reader:
        highs_list.append(row[1])
        low_list.append(row[3])
print(highs_list)
print(low_list)

#创建图表
plt.subplot(1,2,1)
x=np.linspace(0,10,100)
plt.plot(x,np.sin(x),'r-',label='sin(x)')
plt.plot(x,np.cos(x),'b--',label='cos(x)')
plt.title('三角函数')
plt.legend()    #设置图例
plt.grid(True)  #添加表格
plt.rcParams['font.sans-serif'] = ['SimHei'] # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False # 用来正常显示负号
plt.subplot(1,2,2)
x_scatter=np.random.rand(50)
y_scatter=np.random.rand(50)
plt.scatter(x_scatter,y_scatter,c=x_scatter,cmap='viridis')
plt.title("随机散点图")

plt.show()
pass
