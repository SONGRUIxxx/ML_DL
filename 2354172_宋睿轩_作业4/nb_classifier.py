"""
朴素贝叶斯分类器 —— 西瓜数据集 3.0
采用拉普拉斯修正，对离散属性计算条件概率，连续属性用高斯概率密度。
"""
import math

# ============================================================
# 1. 数据
# ============================================================
data = [
    # (色泽, 根蒂, 敲声, 纹理, 脐部, 触感, 密度, 含糖率, 标签)
    # 标签: 1 = 好瓜, 0 = 坏瓜
    ("青绿", "蜷缩", "浊响", "清晰", "凹陷", "硬滑", 0.697, 0.460, 1),
    ("乌黑", "蜷缩", "沉闷", "清晰", "凹陷", "硬滑", 0.774, 0.376, 1),
    ("乌黑", "蜷缩", "浊响", "清晰", "凹陷", "硬滑", 0.634, 0.264, 1),
    ("青绿", "蜷缩", "沉闷", "清晰", "凹陷", "硬滑", 0.608, 0.318, 1),
    ("浅白", "蜷缩", "浊响", "清晰", "凹陷", "硬滑", 0.556, 0.215, 1),
    ("青绿", "稍蜷", "浊响", "清晰", "稍凹", "软粘", 0.403, 0.237, 1),
    ("乌黑", "稍蜷", "浊响", "稍糊", "稍凹", "软粘", 0.481, 0.149, 1),
    ("乌黑", "稍蜷", "浊响", "清晰", "稍凹", "硬滑", 0.437, 0.211, 1),
    ("乌黑", "稍蜷", "沉闷", "稍糊", "稍凹", "硬滑", 0.666, 0.091, 0),
    ("青绿", "硬挺", "清脆", "清晰", "平坦", "软粘", 0.243, 0.267, 0),
    ("浅白", "硬挺", "清脆", "模糊", "平坦", "硬滑", 0.245, 0.057, 0),
    ("浅白", "蜷缩", "浊响", "模糊", "平坦", "软粘", 0.343, 0.099, 0),
    ("青绿", "稍蜷", "浊响", "稍糊", "凹陷", "硬滑", 0.639, 0.161, 0),
    ("浅白", "稍蜷", "沉闷", "稍糊", "凹陷", "硬滑", 0.657, 0.198, 0),
    ("乌黑", "稍蜷", "浊响", "清晰", "稍凹", "软粘", 0.360, 0.370, 0),
    ("浅白", "蜷缩", "浊响", "模糊", "平坦", "硬滑", 0.593, 0.042, 0),
    ("青绿", "蜷缩", "沉闷", "稍糊", "稍凹", "硬滑", 0.719, 0.103, 0),
]

# 测试样本
test = ("乌黑", "稍蜷", "浊响", "清晰", "稍凹", "软粘", 0.361, 0.371)

# 属性名（仅用于显示）
discrete_names = ["色泽", "根蒂", "敲声", "纹理", "脐部", "触感"]
continuous_names = ["密度", "含糖率"]
class_names = {1: "好瓜", 0: "坏瓜"}

# 按类别分组
good = [s for s in data if s[8] == 1]
bad  = [s for s in data if s[8] == 0]


# ============================================================
# 2. 工具函数
# ============================================================
def gaussian_pdf(x, mean, var):
    """高斯概率密度函数"""
    if var <= 0:
        var = 1e-10
    return (1 / math.sqrt(2 * math.pi * var)) * math.exp(-(x - mean)**2 / (2 * var))


def collect_all_values(data, col_idx):
    """收集某离散属性的所有可能取值"""
    return sorted(set(s[col_idx] for s in data))


# ============================================================
# 3. NaiveBayes 分类器
# ============================================================
class NaiveBayes:
    """带拉普拉斯修正的朴素贝叶斯分类器"""

    def __init__(self, data, class_names):
        self.data = data
        self.class_names = class_names
        self.classes = sorted(set(s[-1] for s in data))
        self.n_class = len(self.classes)

        # 按类别分组
        self.grouped = {c: [s for s in data if s[-1] == c] for c in self.classes}

        # 所有离散属性的可能取值
        self.all_vals = {}
        for i in range(6):
            self.all_vals[i] = collect_all_values(data, i)

        # --- 先验概率（拉普拉斯修正） ---
        self.prior = {}
        for c in self.classes:
            self.prior[c] = (len(self.grouped[c]) + 1) / (len(data) + self.n_class)

        # --- 离散属性条件概率（拉普拉斯修正） ---
        self.cond_prob = {}
        for c in self.classes:
            samples = self.grouped[c]
            for i in range(6):
                Ni = len(self.all_vals[i])
                for val in self.all_vals[i]:
                    cnt = sum(1 for s in samples if s[i] == val)
                    self.cond_prob[(i, val, c)] = (cnt + 1) / (len(samples) + Ni)

        # --- 连续属性高斯参数 ---
        self.gauss_params = {}
        for c in self.classes:
            samples = self.grouped[c]
            for i in [6, 7]:
                vals = [s[i] for s in samples]
                mean = sum(vals) / len(vals)
                var  = sum((v - mean)**2 for v in vals) / len(vals)
                self.gauss_params[(i, c)] = (mean, var)

    def predict(self, sample, verbose=True):
        """预测样本类别，返回 (预测类别, 各类别对数后验)"""
        log_probs = {}

        for c in self.classes:
            lp = math.log(self.prior[c])

            # 离散属性
            for i in range(6):
                val = sample[i]
                p = self.cond_prob.get((i, val, c))
                if p is None:
                    Ni = len(self.all_vals[i])
                    p = 1 / (len(self.grouped[c]) + Ni)
                lp += math.log(p)

            # 连续属性（高斯概率密度）
            for i in [6, 7]:
                val = sample[i]
                mean, var = self.gauss_params[(i, c)]
                pdf = gaussian_pdf(val, mean, var)
                lp += math.log(pdf)

            log_probs[c] = lp

        # 选出后验最大的类别
        pred = max(log_probs, key=log_probs.get)

        # 归一化概率
        probs = {c: math.exp(lp) for c, lp in log_probs.items()}
        total = sum(probs.values())
        norm_probs = {c: p / total for c, p in probs.items()}

        if verbose:
            print("=" * 55)
            print("  朴素贝叶斯分类结果")
            print("=" * 55)
            print(f"  测试样本: 色泽={sample[0]}, 根蒂={sample[1]}, "
                  f"敲声={sample[2]}")
            print(f"            纹理={sample[3]}, 脐部={sample[4]}, "
                  f"触感={sample[5]}")
            print(f"            密度={sample[6]:.3f}, 含糖率={sample[7]:.3f}")
            print()
            for c in self.classes:
                name = self.class_names.get(c, f"类别{c}")
                lp = log_probs[c]
                print(f"  ln P({name}|样本) = {lp:.4f}  "
                      f"({norm_probs[c]:.2%})")
            print()
            print(f"  >>> 预测: {self.class_names.get(pred, pred)} <<<")

        return pred, log_probs


# ============================================================
# 4. 运行
# ============================================================
if __name__ == "__main__":
    nb = NaiveBayes(data, class_names)
    pred, _ = nb.predict(test, verbose=True)
