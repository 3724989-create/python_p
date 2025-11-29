import numpy as np
import operator
data=[] #保存样本的列表
for i in range(100):
    x=np.random.uniform(-10.,10.)   #随机采样输入x
    #采样高斯噪声
    eps=np.random.normal(0,0.01)
    #得到模型输出
    y=1.889*x+0.99+eps
    data.append([x,y])#样本点
data=np.array(data)#转换为二维numpy
def mse(b,w,points):
    #更具当前w,b参数计算方差损失
    total_error=0
    for i in range(0,len(points)):
        x=points[i,0]#获得i号点的输出x
        y = points[i, 1]  # 获得i号点的输出y
        #计算差平方，累加
        total_error+=(y-(w*x+b))**2
        #求平均
        return total_error/float(len([points]))
def step_gradient(b_current,w_current,points,lr):
    #计算误差函数在所有点上的导数，并更新w,b
    b_gradient=0
    w_gradient = 0
    M=float(len(points))
    for i in range (0,len(points)):
        x=points[i,0]#获得i号点的输出x
        y = points[i, 1]  # 获得i号点的输出y
        y_pred=x*w_current+b_current
        error=y-y_pred
        # 误差函数对b的导数: -2/M * sum(y_i - (w*x_i + b))
        b_gradient += (-2 / M) * error

        # 误差函数对w的导数: -2/M * sum(x_i * (y_i - (w*x_i + b)))
        w_gradient += (-2 / M) * x * error
        #根据梯度湘江发更新w,b，lr为学习率
        new_b=b_current-(b_gradient*lr)
        new_w = w_current - (w_gradient * lr)
        return [new_b,new_w]
def gradient_descent(points,starting_b,starting_w,lr,num_iterations):
        #循环w,b
        b=starting_b
        w=starting_w
        #根据一下算法更新
        for step in range(num_iterations):
            b,w=step_gradient(b,w,np.array(points),lr)
            loss=mse(b,w,points)
            if step%50==0:
                print(f"iteration:{step},loss:{loss}")
        return [b,w]
def main():
    lr=0.005
    initial_b=0
    initial_w=0
    num_iterations=1000
    [b,w]=gradient_descent(data,initial_b,initial_w,lr,num_iterations)
    loss=mse(b,w,data)
    print(f"Final loss:{loss},w:{w},b:{b}")
if __name__ =="__main__":
    main()