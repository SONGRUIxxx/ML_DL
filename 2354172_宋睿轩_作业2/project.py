import math
from collections import Counter

# ====================== 熵 ======================
def entropy(dataset):
    total = len(dataset)
    label_counts = Counter(row[-1] for row in dataset)
    ent = 0.0
    for cnt in label_counts.values():
        p = cnt / total
        ent -= p * math.log2(p)
    return ent

# ====================== 离散属性：信息增益 ======================
def info_gain_discrete(dataset, idx):
    base_ent = entropy(dataset)
    vals = set(row[idx] for row in dataset)
    new_ent = 0.0
    for v in vals:
        sub = [r for r in dataset if r[idx] == v]
        w = len(sub) / len(dataset)
        new_ent += w * entropy(sub)
    return base_ent - new_ent

# ====================== 连续属性：信息增益（二分）======================
def info_gain_continuous(dataset, idx):
    values = sorted(set(float(row[idx]) for row in dataset))
    if len(values) == 1:
        return 0, values[0]

    best_gain = 0
    best_split = 0
    base_ent = entropy(dataset)

    for i in range(len(values)-1):
        split = (values[i] + values[i+1]) / 2
        left = [r for r in dataset if float(r[idx]) <= split]
        right = [r for r in dataset if float(r[idx]) > split]
        w1 = len(left)/len(dataset)
        w2 = len(right)/len(dataset)
        gain = base_ent - w1*entropy(left) - w2*entropy(right)
        if gain > best_gain:
            best_gain = gain
            best_split = split
    return best_gain, best_split

# ====================== 信息增益比 ======================
def iv_discrete(dataset, idx):
    vals = set(row[idx] for row in dataset)
    iv = 0.0
    for v in vals:
        sub = [r for r in dataset if r[idx]==v]
        p = len(sub)/len(dataset)
        iv -= p*math.log2(p)
    return iv

def gain_ratio(dataset, idx, is_cont):
    if not is_cont:
        gain = info_gain_discrete(dataset, idx)
        iv = iv_discrete(dataset, idx)
    else:
        gain, split = info_gain_continuous(dataset, idx)
        iv = 1.0
    if iv == 0:
        return 0, None
    return gain / iv, split if is_cont else None

# ====================== 选最优特征 ======================
def best_feature(dataset, is_continuous):
    best_idx = -1
    best_gr = -1
    best_split = None
    n_features = len(dataset[0])-1

    for i in range(n_features):
        gr, split = gain_ratio(dataset, i, is_continuous[i])
        if gr > best_gr:
            best_gr = gr
            best_idx = i
            best_split = split
    return best_idx, best_split

# ====================== 建树 ======================
def majority(class_list):
    return Counter(class_list).most_common(1)[0][0]

def create_tree(dataset, labels, is_continuous):
    classes = [row[-1] for row in dataset]
    if classes.count(classes[0]) == len(classes):
        return classes[0]
    if len(dataset[0]) == 1:
        return majority(classes)

    best_idx, best_split = best_feature(dataset, is_continuous)
    best_label = labels[best_idx]
    tree = {best_label: {}}

    if is_continuous[best_idx]:
        tree[best_label]["<=" + str(round(best_split,3))] = \
            create_tree([r[:best_idx]+r[best_idx+1:] for r in dataset if float(r[best_idx])<=best_split],
                        labels[:best_idx]+labels[best_idx+1:],
                        is_continuous[:best_idx]+is_continuous[best_idx+1:])
        tree[best_label][">" + str(round(best_split,3))] = \
            create_tree([r[:best_idx]+r[best_idx+1:] for r in dataset if float(r[best_idx])>best_split],
                        labels[:best_idx]+labels[best_idx+1:],
                        is_continuous[:best_idx]+is_continuous[best_idx+1:])
    else:
        vals = set(row[best_idx] for row in dataset)
        for v in vals:
            sub = [r[:best_idx]+r[best_idx+1:] for r in dataset if r[best_idx]==v]
            tree[best_label][v] = create_tree(sub,
                                              labels[:best_idx]+labels[best_idx+1:],
                                              is_continuous[:best_idx]+is_continuous[best_idx+1:])
    return tree

# ====================== 题目要求数据集 ======================
# 去掉密度，去掉编号9，保留含糖率
data = [
    ["青绿","蜷缩","浊响","清晰","凹陷","硬滑",0.460,"是"],
    ["乌黑","蜷缩","沉闷","清晰","凹陷","硬滑",0.376,"是"],
    ["乌黑","蜷缩","浊响","清晰","凹陷","硬滑",0.264,"是"],
    ["青绿","蜷缩","沉闷","清晰","凹陷","硬滑",0.318,"是"],
    ["浅白","蜷缩","浊响","清晰","凹陷","硬滑",0.215,"是"],
    ["青绿","稍蜷","浊响","清晰","稍凹","软粘",0.237,"是"],
    ["乌黑","稍蜷","浊响","稍糊","稍凹","软粘",0.149,"是"],
    ["乌黑","稍蜷","浊响","清晰","稍凹","硬滑",0.211,"是"],
    ["青绿","硬挺","清脆","清晰","平坦","软粘",0.267,"否"],
    ["浅白","硬挺","清脆","模糊","平坦","硬滑",0.057,"否"],
    ["浅白","蜷缩","浊响","模糊","平坦","软粘",0.099,"否"],
    ["青绿","稍蜷","浊响","稍糊","凹陷","硬滑",0.161,"否"],
    ["浅白","稍蜷","沉闷","稍糊","凹陷","硬滑",0.198,"否"],
    ["乌黑","稍蜷","浊响","清晰","稍凹","软粘",0.370,"否"],
    ["浅白","蜷缩","浊响","模糊","平坦","硬滑",0.042,"否"],
    ["青绿","蜷缩","沉闷","稍糊","稍凹","硬滑",0.103,"否"]
]

labels = ["色泽","根蒂","敲声","纹理","脐部","触感","含糖率"]
is_cont = [False,False,False,False,False,False,True]  # 含糖率连续

# ====================== 运行 ======================
if __name__ == "__main__":
    tree = create_tree(data, labels, is_cont)
    import json
    print("决策树")
    print(json.dumps(tree, indent=2, ensure_ascii=False,sort_keys=True))