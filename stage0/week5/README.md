# 第 5 周 · 从零实现线性回归与逻辑回归

目标：**达到阶段 0 的验收标准。** 不借助现成机器学习库，独立写出线性回归和逻辑回归的训练代码，并能讲清每一步推导、每个张量的 shape。

这一周是前四周的汇合点：

| 用到的 | 来自 |
| --- | --- |
| 向量化、shape 推理 | 第 1～2 周 |
| `mse_loss` / `mse_grad`、`logistic_loss` / `logistic_grad`、`numerical_grad`、`rel_error` | 第 3 周（`week3/grads.py`，直接 import，不重写） |
| 为什么线性回归用 MSE、逻辑回归用交叉熵 | 第 4 周（高斯噪声 → MSE，伯努利 → 交叉熵） |

每次课还是：**先讲它解决什么问题 → 纸上推导 → 小例子手算 → 写代码 → 测试 / 画图验证 → 口述**。

## 进度与安排

下面的日期是建议，有冲突就在这里改。每次课结束后，在“时长”一栏记下实际用时。

| 次 | 建议日期 | 内容 | 时长 | 状态 / 产出 |
| --- | --- | --- | --- | --- |
| 1 | 12-21 | 偏置技巧 `add_bias`；正规方程：令梯度 = 0 推出 XᵀXw = Xᵀy，为什么用 `solve` 不用 `inv` | 1 h | ✅ [笔记](2026-12-21-bias-and-normal-equation.md)，`figures/bias-vs-no-bias.png` |
| 2 | 12-22 | 梯度下降 `gradient_descent`（线性、逻辑回归共用）；和正规方程对照，画损失曲线 | 30 min | ✅ [笔记](2026-12-22-gradient-descent.md)，`figures/linear-gd-vs-normal.png` |
| 3 | 12-23 | 逻辑回归训练：`predict_proba` / `predict` / `accuracy`；损失曲线 + 决策边界（为什么边界是一条直线） | 1 h 10 min（3、4 次合并：理论 40 min + 代码 30 min） | ✅ [笔记](2026-12-23-logistic-regression-and-learning-rate.md)，`figures/logistic-boundary.png` |
| 4 | 12-23 | 学习率实验（太小 / 合适 / 震荡但收敛 / 发散）并解释；`grad_check` 嵌入训练；特征尺度的影响 | 见第 3 次 | ✅ 笔记同上，`figures/learning-rate.png` |
| 5 | 12-23 | 口述自检 + 一页总结；对照阶段 0 验收清单逐项打勾 | 40 min | ✅ [笔记](2026-12-23-stage0-self-check.md)，验收清单全部完成 |

## 文件

| 文件 | 内容 | 谁写 |
| --- | --- | --- |
| `README.md` | 本文件 | Claude |
| `YYYY-MM-DD-<topic>.md` | 每次课的英文学习笔记 | Claude 整理 |
| `derivations/` | 手写推导（正规方程、决策边界） | 自己 |
| `figures/` | 实验图（PNG），由 `experiments.py` 生成 | 脚本 |
| `data.py` | 造数据：带噪声的线性数据、两团二维点 | Claude（不是练习内容） |
| `train.py` | `add_bias`、`normal_equation`、`gradient_descent`、`predict_proba`、`predict`、`accuracy`、`grad_check` | 骨架由 Claude 写，函数体自己写 |
| `test_train.py` | pytest，按次分组（13 个） | Claude |
| `experiments.py` | 画图实验：`linear` / `logistic` / `lr` 三个子命令，只调用你写的函数 | Claude |

骨架这次一次性建好，但**只做当次课对应的 TODO**；后面几次的测试先失败是正常的。

## 环境（Windows PowerShell）

```powershell
Set-Location -LiteralPath 'D:\AAA000AI\stage0\week5'
..\week1\.venv\Scripts\python.exe -m pytest -q                      # 全部
..\week1\.venv\Scripts\python.exe -m pytest -q -k normal_equation   # 只跑某一部分
..\week1\.venv\Scripts\python.exe experiments.py linear             # 第 2 次起：画图
```

## 第 1 次 · 偏置与正规方程

1. **问题**：第 3 周的模型是 ŷ = Xw，没有截距 b。数据 y = 2x₁ − 3x₂ + 4 里的 “+4” 怎么办？想一想：给 X 加一列全 1，w 多一个分量，为什么就等价于加了 b？`add_bias` 之后 shape 怎么变？
2. **推导（纸上）**：第 3 周已知 ∇L = (2/n)Xᵀ(Xw − y)。MSE 是开口向上的“碗”，最低点梯度为 0。令它等于 0，解出 w。
3. **想一想**：XᵀX 的 shape 是什么？什么时候它不可逆？为什么用 `np.linalg.solve(A, b)` 而不是 `inv(A) @ b`？
4. **代码**：`add_bias`、`normal_equation`；无噪声数据应**精确**恢复 (2, −3, 4)。
5. 顺带：第 4 周说过，MSE 是高斯噪声下的 MLE，所以正规方程给出的就是这个模型的最大似然解。

## 第 2 次 · 梯度下降

1. **问题**：有了解析解，为什么还要梯度下降？（提示：d 很大时 XᵀX 是 d × d；以后的神经网络根本没有解析解。）
2. **代码**：`gradient_descent(loss_fn, grad_fn, w0, lr, n_steps)`，返回最终 w 和每步的 loss。注意不能改动 `w0`；`loss_fn` 用 `lambda` 把 X、y “包进去”。
3. **验证**：2000 步后应和正规方程一致到 1e-6；`experiments.py linear` 画出损失曲线。
4. **想一想**：解析解和梯度下降为什么会接近？什么情况下会不同？

## 第 3 次 · 逻辑回归

1. **代码**：`predict_proba`、`predict`、`accuracy`；用**同一个** `gradient_descent` 训练逻辑回归，只换 loss 和 grad。
2. **推导**：p = 0.5 ⇔ x·w = 0。在二维里，w₁x₁ + w₂x₂ + b = 0 是什么图形？为什么逻辑回归叫“线性分类器”？
3. **验证**：`experiments.py logistic`，看损失曲线和决策边界；准确率应 > 0.9。
4. **想一想**：两团点完全分开时，继续训练 w 会怎样？（提示：loss 能不能降到 0？）

## 第 4 次 · 学习率与梯度检验

1. **实验**：`experiments.py lr` 跑 4 个学习率，**先预测**每条曲线的样子再运行，然后解释：太小、合适、震荡但还收敛、发散。
2. **代码**：`grad_check`（复用 `numerical_grad` 和 `rel_error`）。想一想：为什么在训练快结束、梯度接近 0 时做梯度检验，相对误差反而会变大？所以脚本在第 3 步检查。
3. **可选**：把某一列特征乘以 100，再用原来的学习率训练，会发生什么？标准化为什么能救回来？

## 第 5 次 · 口述自检与阶段 0 验收

- 学习率过大时，损失曲线是什么样？背后的原因是什么？
- 解析解和梯度下降的结果为什么接近？什么时候会不同？
- 从 “y 服从什么分布” 出发，讲一遍逻辑回归从模型到训练的全过程（每一步说出 shape）。
- 对照 [阶段 0 验收清单](../阶段%200%20学习路线：从地基到手写回归.md) 逐项打勾，写一页总结。

## 推送到 GitHub（每次学完）

```powershell
Set-Location -LiteralPath 'D:\AAA000AI'
git status
git add stage0/week5
git status
git commit -m "week5: <what you did> (YYYY-MM-DD)"
git push
```
