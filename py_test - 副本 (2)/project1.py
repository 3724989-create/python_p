grades=[85,2,78,90,88]
#计算平均分
average=sum(grades)/len(grades)
print (f"平均分：{average}")
#添加新成绩
grades.append(95)
print(f"添加后成绩单:{grades}")
#找出最高分和最低分
print(f"最高分:{max(grades)}")
print(f"最低分:{min(grades)}")
#排序成绩
grades.sort()
print(f"排序后成绩:{grades}")
#切片获取前三名
top_three=grades[-3:]
print(f"前三名:{top_three}")