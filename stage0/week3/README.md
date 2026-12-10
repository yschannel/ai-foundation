# 第 3 周 · 梯度与向量化求导

目标：手推线性回归（MSE）和逻辑回归（交叉熵）对 `w` 的梯度，每一步都标出 shape，再用数值梯度验证推导是否正确。

每次课都按这个顺序走：**先在纸上推导**（标出每个量的 shape），再用 2 个样本、2 个特征的小例子手算一遍，最后写代码，用测试验证。这周的关键习惯是**先手推再写代码**。核心公式要自己推，不要直接抄结论。

## 已有基础与本周重点

- 已经会：σ'(t) = σ(t)(1 − σ(t))，MSE 梯度为 (2/n)·Xᵀ(Xw − y)。这周要**不看笔记重新推一遍**，并把每一步的 shape 写清楚。
- 缺口：梯度是一个**向量**（和 `w` 同 shape）；点积和矩阵乘法在求导里起什么作用；如何把“逐个分量求导”写成矩阵形式。
- 讲法：数学推导本身已经熟的部分快速带过，多讲它在深度学习训练里起什么作用（loss、梯度下降、反向传播）。
- 讲新概念：先讲它要解决什么问题、从哪来，再讲内容；已经学过的数学一句话带过。
- 第 2 周可以直接用上的：`softmax`、`cross_entropy`、`EPS`，以及“循环版对照向量化版”的测试思路。数值梯度本质上就是“循环版的导数”。

## 进度与安排

参考前两周的实际用时，4 个任务拆成 5 次课。下面的日期都是建议，有变化就在这里改。（12-07：因中断几天，整体顺延 2 天。）每次课结束后，在“时长”一栏记下实际用时。

| 次 | 建议日期 | 内容 | 时长 | 状态 / 产出 |
| --- | --- | --- | --- | --- |
| 1 | 12-07 | 梯度是向量：标量对向量求导、shape 规则、`a·w` 与 `w·w` 的梯度、矩阵形式的链式法则 | 2 h | ✓ 热身 3 题、读 Parr & Howard 到 Jacobian、Q0–Q3、补充训练流程全图、3B1B 深度学习 Part 1+2，`2026-12-07-gradient-is-a-vector.md` |
| 2 | 12-08 | 线性回归：手推 MSE 梯度（标 shape），重推 σ'(t)，手算小例子 | 1 h 40 min | ✓ 推出 (2/n)·Xᵀ(Xw − y)，弄清 Xᵀ 的来历；两组小例子硬算对照；新例子复现（L 误写成向量，已纠正）；σ' 最大值 0.25（t = 0），`2026-12-08-linear-regression-gradient.md` |
| 3 | 12-09 | 逻辑回归：手推交叉熵梯度，确认 (1/n)·Xᵀ(σ(Xw) − y) | 1 h 10 min | ✓ 先补了逻辑回归 vs 线性回归、MSE vs 交叉熵（σ' 被约掉）、logit、softmax 与 K；推出梯度并手算小例子对照；Xᵀ 的理由两次说成 shape（第 5 次复查），`2026-12-09-logistic-regression-gradient.md` |
| 4 | 12-10 | `numerical_grad`：中心差分，先在简单函数上验证 | 1 h | ✓ 先讲了为什么需要数值梯度（验算工具），前向 / 后向 / 中心差分，多元手算 (8, 3)，ε 的取舍；实现 `numerical_grad`，6 个测试通过；漏写恢复 `w[i]` 时测试仍通过，加严格容差后抓到，`2026-12-10-numerical-gradient.md` |
| 5 | 12-11 | 梯度检验：用数值梯度检验 MSE 和逻辑回归的梯度，相对误差；口述自检，第 3 周收尾 | – | – |
| – | 12-12 | 开始第 4 周：概率与最大似然 | – | – |

## 文件

| 文件 | 内容 | 谁写 |
| --- | --- | --- |
| `README.md` | 本文件 | Claude |
| `YYYY-MM-DD-<topic>.md` | 每次课的英文学习笔记 | Claude 整理 |
| `derivations/` | 手写推导的照片或扫描件 | 自己 |
| `grads.py` | 损失函数、解析梯度、`numerical_grad`、`rel_error` | 骨架由 Claude 写，函数体自己写 |
| `test_grads.py` | pytest：先检查 shape，再检查值，最后和数值梯度对照 | Claude |

骨架在对应的那次课开始时再建，不提前建。

## 环境（Windows PowerShell）

直接用第 1 周的虚拟环境。在 `week3` 目录下运行：

```powershell
Set-Location -LiteralPath 'D:\AAA000AI\stage0\week3'
..\week1\.venv\Scripts\python.exe -m pytest -q
```

## 第 1 次 · 梯度是向量

1. 热身（5 分钟，不看笔记）：第 2 周自检的 3 题。shift invariance；距离矩阵写法 A、B 的 shape；忘了 `keepdims` 时，哪种情况报错、哪种情况悄悄算错。
2. 阅读 Parr & Howard 的开头部分，到 *gradient* 和 *Jacobian* 的定义为止，后面的先不读。 [The Matrix Calculus You Need For Deep Learning](https://explained.ai/matrix-calculus/)
3. 可选（看视频比读文字更好理解时再看）：3Blue1Brown 微积分系列里讲链式法则的那一集。 [Essence of calculus](https://www.3blue1brown.com/topics/calculus)
4. 手推，`w` 为 `(d,)`：
   - f(w) = a·w，梯度是什么？shape 是什么？
   - f(w) = w·w = ‖w‖²，梯度是什么？用 d = 2 逐个分量验证。
   - 为什么损失（一个标量）对 `w` 的梯度，shape 一定和 `w` 相同？

读的时候，遇到不懂的英文和概念随时贴；读完再做预测题和巩固题。

## 第 2 次 · 线性回归的梯度

- 损失：L(w) = (1/n)·‖Xw − y‖²，其中 `X` 为 `(n, d)`，`w` 为 `(d,)`，`y` 为 `(n,)`。
- 设残差 r = Xw − y，`(n,)`。先写 L 对 r 的梯度，再用链式法则得到 L 对 w 的梯度。每一步都标 shape，重点想清楚：`Xᵀ` 从哪里来？
- 手算一个 n = 2、d = 2 的例子，用逐个分量求偏导的结果对照矩阵公式。
- 重推 σ'(t) = σ(t)(1 − σ(t))，下次课要用。

## 第 3 次 · 逻辑回归的梯度

- 模型：p = σ(Xw)，`(n,)`；标签 y ∈ {0, 1}，`(n,)`。
- 损失：L(w) = −(1/n)·Σ [yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ)]。这是第 2 周交叉熵在二分类下的特例。
- 链式法则：L → p → z = Xw → w。目标是推出 (1/n)·Xᵀ(σ(Xw) − y)。想一想：σ' 那一项为什么会被约掉？
- 对比 MSE 的梯度：两者形式为什么这么像？

## 第 4 次 · 数值梯度

- 中心差分：∂f/∂wᵢ ≈ [f(w + ε·eᵢ) − f(w − ε·eᵢ)] / (2ε)，其中 eᵢ 是第 i 个分量为 1、其余为 0 的向量。
- 实现 `numerical_grad(f, w, eps=1e-5)`：`f` 接收 `(d,)`，返回标量；输出 `(d,)`。这里**允许用循环**，循环每个分量即可。
- 先在答案已知的函数上验证，比如 f(w) = ‖w‖²，梯度应为 2w。
- 注意：修改 `w[i]` 之后要**改回去**，否则会污染后续计算（回忆第 2 周 `fill_diagonal` 原地修改的教训）。最好在副本上操作。

## 第 5 次 · 梯度检验与自检

- 相对误差：‖g_analytic − g_numeric‖ / max(‖g_analytic‖ + ‖g_numeric‖, 很小的数)。一般应在 1e-6 量级或更小。 [CS231n: Gradient checks](https://cs231n.github.io/neural-networks-3/#gradcheck)
- 全程用 `float64`；`eps` 太大会截断误差大，太小会舍入误差大（回忆第 2 周的 cancellation）。
- 故意改错一个系数，比如漏掉 2 或漏掉 1/n，看看相对误差会变成多大。
- 口述自检（不看笔记）：
  - 为什么损失对 `w` 的梯度 shape 一定和 `w` 相同？
  - 梯度检验的相对误差过大时，你会排查哪几个常见原因？

## 推送到 GitHub（每次学完）

```powershell
Set-Location -LiteralPath 'D:\AAA000AI'
git status
git add stage0/week3
git status
git commit -m "week3: <what you did> (YYYY-MM-DD)"
git push
```
