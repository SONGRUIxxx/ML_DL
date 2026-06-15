# ====================== 完整代码（直接复制运行）======================
import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.metrics import accuracy_score

# 西瓜数据集3.0α
X = np.array([
    [0.697, 0.460], [0.774, 0.376], [0.634, 0.264], [0.608, 0.318],
    [0.556, 0.215], [0.403, 0.237], [0.481, 0.149], [0.437, 0.211],
    [0.666, 0.091], [0.243, 0.267], [0.245, 0.057], [0.343, 0.099],
    [0.639, 0.161], [0.657, 0.198], [0.360, 0.370], [0.593, 0.042],
    [0.719, 0.103]
])
y = np.array([1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0])

# 要测试的 gamma
gamma_list = [0.1, 1, 10, 100, 200, 500, 1000,2000, 5000, 10000]

# 输出结果
print("γ\t支持向量数\t准确率")
print("-"*30)
for gamma in gamma_list:
    model = svm.SVC(kernel='poly', degree=2, gamma=gamma, C=1)
    model.fit(X, y)
    n_sv = len(model.support_vectors_)
    acc = accuracy_score(y, model.predict(X))
    print(f"{gamma}\t{n_sv}\t\t{acc:.2f}")

# 画图（自动出4张图）
def plot_all():
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    for i, gamma in enumerate(gamma_list):
        model = svm.SVC(kernel='poly', degree=2, gamma=gamma, C=1)
        model.fit(X, y)

        # 绘制背景
        x_min, x_max = X[:,0].min()-0.1, X[:,0].max()+0.1
        y_min, y_max = X[:,1].min()-0.1, X[:,1].max()+0.1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01),
                             np.arange(y_min, y_max, 0.01))
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)

        plt.figure(figsize=(6,4))
        plt.contourf(xx, yy, Z, cmap=plt.cm.coolwarm, alpha=0.5)
        plt.scatter(X[:,0], X[:,1], c=y, cmap=plt.cm.coolwarm, s=100)
        
        # 圈出支持向量
        plt.scatter(model.support_vectors_[:,0],
                    model.support_vectors_[:,1],
                    s=200, linewidth=2, facecolors='none', edgecolors='black')
        
        plt.title(f"γ={gamma} | 支持向量数={len(model.support_vectors_)}")
        plt.xlabel("密度")
        plt.ylabel("含糖率")
        plt.show()

plot_all()