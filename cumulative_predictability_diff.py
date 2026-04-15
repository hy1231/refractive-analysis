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

# 计算两个模型的残差
residuals_0_05 = np.abs(y_0_05 - y_pred_0_05)
residuals_0_25 =  np.abs(y_0_25 - y_pred_0_25)

# 对残差进行排序
# sorted_residuals_0_05 = np.sort(residuals_0_05)
# sorted_residuals_0_25 = np.sort(residuals_0_25)
sorted_residuals_0_05 = residuals_0_05
sorted_residuals_0_25 = residuals_0_25


# 计算累积误差
cumulative_residuals_0_05 = np.cumsum(sorted_residuals_0_05)
cumulative_residuals_0_25 = np.cumsum(sorted_residuals_0_25)

# 标准化累积误差
total_abs_residuals_0_05 = np.sum(np.abs(residuals_0_05))
total_abs_residuals_0_25 = np.sum(np.abs(residuals_0_25))
cumulative_predictability_0_05 = cumulative_residuals_0_05 / total_abs_residuals_0_05
cumulative_predictability_0_25 = cumulative_residuals_0_25 / total_abs_residuals_0_25

# 绘制累积可预测性曲线
plt.figure(figsize=(10, 5))

plt.plot(cumulative_predictability_0_05, label='0.05D组累积可预测性')
plt.plot(cumulative_predictability_0_25, label='0.25D组累积可预测性')
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 使用微软雅黑
plt.rcParams['axes.unicode_minus']=False  # 正确显示负号

plt.xlabel('样本数量')
plt.ylabel('累积可预测性')
plt.title('累积可预测性曲线')
plt.legend()
plt.grid(True)
plt.savefig(f"{output_dir}/累积可预测性曲线.png")
plt.close()
