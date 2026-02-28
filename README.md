# 强化学习入门 — 从零开始

本项目是一个循序渐进的强化学习学习项目，包含从基础概念到经典算法的完整实现，所有代码均附有详细的中文注释。

## 学习路线

```
01 基础概念 → 02 Q-Learning → 03 SARSA → 04 DQN → 05 策略梯度 → 06 Actor-Critic
```

| 章节 | 主题 | 核心内容 | 环境 |
|------|------|----------|------|
| 01_basics | 基础概念 | 认识环境、状态、动作、奖励 | CartPole-v1 |
| 02_q_learning | Q-Learning | 表格型 Q-Learning，贝尔曼方程 | FrozenLake-v1, Taxi-v3 |
| 03_sarsa | SARSA | On-policy vs Off-policy 对比 | CliffWalking-v1 |
| 04_dqn | DQN | 深度Q网络，经验回放，目标网络 | CartPole-v1 |
| 05_policy_gradient | 策略梯度 | REINFORCE 算法 | CartPole-v1 |
| 06_actor_critic | Actor-Critic | A2C，优势函数 | CartPole-v1 |

## 环境搭建

```bash
# 1. 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac

# 2. 安装依赖
pip install -r requirements.txt
```

## 如何使用

每个章节的脚本都可以独立运行，按顺序学习即可：

```bash
# 例如运行第一章的环境介绍
python 01_basics/01_env_intro.py

# 运行第二章的 Q-Learning
python 02_q_learning/01_frozen_lake.py
```

## 技术栈

- **Python 3.10+**
- **Gymnasium** — 强化学习环境标准库
- **NumPy** — 数值计算
- **Matplotlib** — 训练曲线可视化
- **PyTorch** — 深度学习框架（第四章起使用）
