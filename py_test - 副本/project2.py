import random # 1. 生成随机列表 data_list
def generate_random_list(size=10000, min_val=0, max_val=255):
    return [random.randint(min_val, max_val) for _ in range(size)]
def calculate_histogram(data_list, min_val=0, max_val=255):
    histogram=[0]*(max_val-min_val+1)
    #初始化histogram,+1避免越界
    for num in  data_list:
        #遍历data_list中的元素
        if min_val<=num<=max_val:
            histogram[num-min_val]+=1
    return histogram

print("=== 生成随机列表和计算直方图 ===\n")
# 生成随机列表
print("1. 生成随机列表...")
data_list = generate_random_list(10000) 
print(f"生成了 {len(data_list)} 个随机整数")
print(f"前10个元素: {data_list[:10]}") 
print(f"数值范围: {min(data_list)} ~ {max(data_list)}\n") 
# 计算直方图
print("2. 计算直方图...")
hist_list = calculate_histogram(data_list) 
print(f"直方图列表长度: {len(hist_list)}") 
print(f"直方图前10个元素: {hist_list[:10]}") 
print(f"直方图后10个元素: {hist_list[-10:]}\n")