# 机器学习与深度学习 课程作业

同济大学 | 宋睿轩 | 学号：2354172

## 环境配置

使用 Anaconda 管理环境，配置文件详见 [environment.yml](environment.yml)。

```bash
conda env create -f environment.yml
conda activate ML_DL
```

主要依赖：Python 3.9, PyTorch 2.5, TensorFlow 2.20, scikit-learn 1.6, NumPy, Pandas, Matplotlib, Seaborn 等。

## 作业列表

| 序号 | 作业 | 代码 | 报告 |
|------|------|------|------|
| 1 | 线性判别分析（LDA） | [project1.py](2354172_宋睿轩_作业1/project1.py) | [LDA实验报告](2354172_宋睿轩_作业1/线性判别分析（LDA）作业报告.pdf) |
| 2 | 决策树（Decision Tree） | [project.py](2354172_宋睿轩_作业2/project.py) | [决策树实验报告](2354172_宋睿轩_作业2/决策树作业报告.pdf) |
| 3 | 支持向量机（SVM） | [project.py](2354172_宋睿轩_作业3/project.py) | [SVM实验报告](2354172_宋睿轩_作业3/支持向量机（SVM）实验报告.pdf) |
| 4 | 朴素贝叶斯分类 | [nb_classifier.py](2354172_宋睿轩_作业4/nb_classifier.py) | [朴素贝叶斯实验报告](2354172_宋睿轩_作业4/朴素贝叶斯分类实验报告.docx) |
| 5 | 改进K均值聚类 | [improved_kmeans.py](2354172_宋睿轩_作业5/improved_kmeans.py) | [K均值实验报告](2354172_宋睿轩_作业5/自动确定初始聚类中心的改进K均值算法实验报告.pdf) |

## 作业简介

- **LDA**：实现线性判别分析算法，用于数据降维与分类
- **决策树**：实现决策树分类器，包含特征选择与剪枝
- **SVM**：实现支持向量机，使用核方法处理非线性分类问题
- **朴素贝叶斯**：实现朴素贝叶斯分类器，基于概率模型进行分类
- **改进K均值**：实现自动确定初始聚类中心的改进K均值算法，解决传统K均值对初始点敏感的问题
