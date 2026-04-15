import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score  # 用于计算 R²
import os

# 创建 output 文件夹
output_dir = './output'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 读取 Excel 文件
file_path = './data/0.25D组.xlsx' 
df = pd.read_excel(file_path)

# 假设两列数据分别为 'X' 和 'Y'
x = df['术前屈光度']
y = df['实际矫正屈光度']

# 计算趋势线（线性回归）
coefficients = np.polyfit(x, y, 1)
trendline = np.poly1d(coefficients)

# 设置坐标轴的范围
x_min, x_max = x.min() - 1, x.max() + 1
y_min, y_max = y.min() - 1, y.max() + 1



# 计算 R²
y_pred = trendline(x)
r_squared = r2_score(y, y_pred)

# 计算 ±0.25 和 ±0.5 的趋势线
trendline_plus_025 = trendline(x) + 0.25
trendline_minus_025 = trendline(x) - 0.25
trendline_plus_05 = trendline(x) + 0.5
trendline_minus_05 = trendline(x) - 0.5

# 绘制散点图
plt.scatter(x, y, label='Data Points')
plt.margins(x=0.1)
# 设置坐标轴范围
# plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)

# 绘制趋势线
plt.plot(x, trendline(x), color='red', label='Trendline')
plt.plot(x, trendline_plus_025, color='green', linestyle='--', label='Trendline +0.25')
plt.plot(x, trendline_minus_025, color='green', linestyle='--', label='Trendline -0.25')
plt.plot(x, trendline_plus_05, color='blue', linestyle='--', label='Trendline +0.5')
plt.plot(x, trendline_minus_05, color='blue', linestyle='--', label='Trendline -0.5')

# 添加图例
plt.legend(fontsize='small')

# 添加标题和标签
plt.title('散点图和趋势线(0.25D组)')
plt.xlabel('术前屈光度（D）')
plt.ylabel('实际矫正屈光度（D）')
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 使用微软雅黑
plt.rcParams['axes.unicode_minus']=False  # 正确显示负号

# 隐藏边框
for spine in plt.gca().spines.values():
    spine.set_visible(False)

# 仅显示x轴和y轴
plt.gca().spines['left'].set_visible(True)
plt.gca().spines['bottom'].set_visible(True)

# 设置坐标轴的颜色
plt.gca().spines['left'].set_color('black')
plt.gca().spines['bottom'].set_color('black')

# 显示 R² 和趋势线表达式
equation = f'y = {coefficients[0]:.2f}x + {coefficients[1]:.2f}'
r_squared_text = f'R² = {r_squared:.2f}'

plt.text(0.05, 0.95, equation, transform=plt.gca().transAxes, fontsize=12, verticalalignment='top')
plt.text(0.05, 0.90, r_squared_text, transform=plt.gca().transAxes, fontsize=12,verticalalignment='top')

# 显示图形
#plt.show()
plt.savefig(f"{output_dir}/0.25D组.png")
plt.close()