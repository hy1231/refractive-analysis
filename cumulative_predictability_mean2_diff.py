import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score  # 用于计算 R²
from sklearn.metrics import mean_squared_error
import os

# 创建 output 文件夹
output_dir = './output'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 读取 Excel 文件
file_path_0_05 = './data/0.05D组.xlsx' 
file_path_0_25 = './data/0.25D组.xlsx' 
df_0_05 = pd.read_excel(file_path_0_05)
df_0_25 = pd.read_excel(file_path_0_25)

# 假设两列数据分别为 'X' 和 'Y'
x_0_05 = df_0_05['术前屈光度（D）']
x_0_25 = df_0_25['术前屈光度']
y_0_05 = df_0_05['实际矫正屈光度（D）']
y_0_25 = df_0_25['实际矫正屈光度']

# 计算趋势线（线性回归）
coefficients_0_05 = np.polyfit(x_0_05, y_0_05, 1)
coefficients_0_25 = np.polyfit(x_0_25, y_0_25, 1)

trendline_0_05 = np.poly1d(coefficients_0_05)
trendline_0_25 = np.poly1d(coefficients_0_25)

y_pred_0_05 = trendline_0_05(x_0_05)
y_pred_0_25 = trendline_0_25(x_0_25)


# 计算累积均方误差
cumulative_mse_0_05 = [mean_squared_error(y_0_05[:i+1], y_pred_0_05[:i+1]) for i in range(len(y_0_05))]
cumulative_mse_0_25 = [mean_squared_error(y_0_25[:i+1], y_pred_0_25[:i+1]) for i in range(len(y_0_25))]

# 绘制累积均方误差图
plt.plot(cumulative_mse_0_05, label='0.05D组')
plt.plot(cumulative_mse_0_25, label='0.25D组')
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 使用微软雅黑
plt.rcParams['axes.unicode_minus']=False  # 正确显示负号

# 隐藏边框
for spine in plt.gca().spines.values():
    spine.set_visible(False)


# 仅显示x轴和y轴
plt.gca().spines['left'].set_visible(True)
plt.gca().spines['bottom'].set_visible(True)

plt.xlabel('样本数量')
plt.ylabel('累积均方误差')
plt.title('累积均方误差图')
plt.legend()
plt.savefig(f"{output_dir}/累积均方误差图.png")
plt.close()