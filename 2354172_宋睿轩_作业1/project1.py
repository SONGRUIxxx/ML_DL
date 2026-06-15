import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =====================设置Matplotlib支持中文 =====================
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 优先用黑体（SimHei），兼容Linux/macOS
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题

# ===================== 原有数据准备代码 =====================
data = {
    '属性1': [0.666, 0.243, 0.244, 0.342, 0.638, 0.656, 0.359, 0.592, 0.718,
              0.697, 0.774, 0.633, 0.607, 0.555, 0.402, 0.481, 0.436, 0.557],
    '属性2': [0.091, 0.267, 0.056, 0.098, 0.160, 0.197, 0.369, 0.041, 0.102,
              0.460, 0.376, 0.263, 0.317, 0.214, 0.236, 0.149, 0.210, 0.216],
    '类别': ['正例'] * 9 + ['反例'] * 9
}
df = pd.DataFrame(data)

X = df[['属性1', '属性2']].values
y = np.array([0 if label == '正例' else 1 for label in df['类别']])

class LDA:
    def __init__(self):
        self.w = None
        self.projected_data = None

    def fit(self, X, y):
        X0 = X[y == 0]
        X1 = X[y == 1]

        mu0 = np.mean(X0, axis=0)
        mu1 = np.mean(X1, axis=0)

        Sw = np.dot((X0 - mu0).T, (X0 - mu0)) + np.dot((X1 - mu1).T, (X1 - mu1))
        Sb = np.dot((mu0 - mu1).reshape(-1, 1), (mu0 - mu1).reshape(1, -1))

        Sw_inv = np.linalg.inv(Sw)
        self.w = np.dot(Sw_inv, (mu0 - mu1))
        self.projected_data = np.dot(X, self.w)

        return mu0, mu1, Sw, Sb

lda = LDA()
mu0, mu1, Sw, Sb = lda.fit(X, y)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(X[y == 0, 0], X[y == 0, 1], label='正例', color='blue', alpha=0.7)
plt.scatter(X[y == 1, 0], X[y == 1, 1], label='反例', color='red', alpha=0.7)
plt.scatter(mu0[0], mu0[1], color='blue', marker='*', s=200, label='正例中心')
plt.scatter(mu1[0], mu1[1], color='red', marker='*', s=200, label='反例中心')

w_scaled = lda.w / np.linalg.norm(lda.w) * 0.3
plt.arrow(0, 0, w_scaled[0], w_scaled[1], color='green', linewidth=2, label='投影方向w')
plt.xlabel('属性1')
plt.ylabel('属性2')
plt.title('原始数据与LDA投影方向')
plt.legend()
plt.grid(alpha=0.3)

plt.subplot(1, 2, 2)
plt.scatter(lda.projected_data[y == 0], np.zeros_like(lda.projected_data[y == 0]),
            label='正例', color='blue', alpha=0.7)
plt.scatter(lda.projected_data[y == 1], np.zeros_like(lda.projected_data[y == 1]),
            label='反例', color='red', alpha=0.7)

mu0_proj = np.dot(mu0, lda.w)
mu1_proj = np.dot(mu1, lda.w)
plt.scatter(mu0_proj, 0, color='blue', marker='*', s=200)
plt.scatter(mu1_proj, 0, color='red', marker='*', s=200)
plt.xlabel('投影值（一维）')
plt.yticks([])
plt.title('LDA投影后的一维数据')
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

print("=== LDA关键结果 ===")
print(f"1. 正例中心（属性1, 属性2）：{mu0.round(4)}")
print(f"2. 反例中心（属性1, 属性2）：{mu1.round(4)}")
print(f"3. 最优投影方向w：{lda.w.round(4)}")
print(f"4. 正例投影中心：{mu0_proj.round(4)}")
print(f"5. 反例投影中心：{mu1_proj.round(4)}")
print(f"6. 投影后两类中心距离：{abs(mu0_proj - mu1_proj).round(4)}")

proj_df = pd.DataFrame({
    '样本编号': range(1, 19),
    '属性1': df['属性1'],
    '属性2': df['属性2'],
    '类别': df['类别'],
    'LDA投影值': lda.projected_data.round(4)
})
print("\n=== 各样本的LDA投影值 ===")
print(proj_df)