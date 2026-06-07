# DQN Flappy Bird

课程“强化学习与具身智能”作业一的可复现实验项目。项目用 NumPy 从零实现一个轻量
Flappy Bird 环境、经验回放、目标网络、Adam 优化器和 DQN，不依赖 Gym 或 PyTorch。

## 方法

- **Baseline**：两层 MLP（64-64）、经验回放、目标网络、epsilon-greedy、MSE TD 损失。
- **Improved**：Double DQN + Dueling 网络（128-128）+ Huber 损失 + 梯度裁剪。
- **场景优化**：随机探索阶段以 15% 概率拍翅。拍翅会持续影响多个时间步，若像普通
  离散动作一样均匀随机采样，鸟通常在到达第一根管道前就会撞顶。
- **状态输入**：鸟的高度、垂直速度、下一管道水平距离、缺口上下边界、鸟到缺口中心
  的相对距离，共 6 维。相比像素输入，这种低维状态适合 CPU 快速复现实验。

## 快速开始

```powershell
python -m pip install -r requirements.txt
python train.py --variant baseline --episodes 1000 --max-steps 1000
python train.py --variant improved --episodes 1000 --max-steps 1000
python plot_results.py
```

同时运行两种方案（使用相同参数和随机种子）：

```powershell
python experiment.py --episodes 1000 --eval-episodes 30
```

观看模型：

```powershell
python play.py --variant improved --model outputs/improved_model.npz
```

运行测试：

```powershell
python -m unittest discover -s tests -v
```

## 输出文件

- `outputs/*_model.npz`：模型参数。
- `outputs/*_training.csv`：每回合奖励、得分、长度、epsilon 和损失。
- `outputs/*_summary.json`：训练及独立评估摘要。
- `outputs/training_curves.svg`：20 回合移动平均得分曲线。
- `outputs/强化学习与具身智能_DQN_FlappyBird_实验报告.docx`：Word 实验报告，
  附录含完整复现方法和步骤。
- `outputs/实验对比结果.xlsx`：Excel 实验对比结果、逐回合数据、超参数、复现步骤及图表。

当前仓库已包含随机种子 42、训练 1000 回合的实测结果。正式结论最好增加 3 至 5 个
随机种子，并报告均值和标准差。
