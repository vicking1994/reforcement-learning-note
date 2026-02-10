"""
=============================================================
第五章：策略梯度 — REINFORCE 算法
=============================================================

到目前为止，我们学的都是"基于价值"的方法（Value-based）：
    - 学习 Q(s,a)，然后选择 Q 值最大的动作
    - 策略是从 Q 值间接推导出来的

策略梯度（Policy Gradient）是另一大类方法：
    - 直接学习策略 π(a|s)，即"在状态 s 下选择动作 a 的概率"
    - 用神经网络直接输出动作的概率分布
    - 通过梯度上升来优化策略

两种方法的对比：
    ┌─────────────┬──────────────────────┬──────────────────────┐
    │             │   基于价值 (DQN)      │   策略梯度 (PG)       │
    ├─────────────┼──────────────────────┼──────────────────────┤
    │ 学什么       │ Q(s,a) 价值函数      │ π(a|s) 策略函数      │
    │ 怎么选动作   │ 选 Q 值最大的        │ 按概率采样           │
    │ 能处理       │ 离散动作空间         │ 离散 + 连续动作空间   │
    │ 探索方式     │ ε-greedy            │ 天然随机（概率采样）  │
    └─────────────┴──────────────────────┴──────────────────────┘

REINFORCE 算法（最简单的策略梯度方法）：
    1. 用策略网络 π_θ(a|s) 跑完一整个回合，记录所有 (s, a, r)
    2. 计算每一步的"回报" G_t = r_t + γ*r_{t+1} + γ²*r_{t+2} + ...
    3. 计算策略梯度并更新：
       ∇J(θ) = E[Σ_t ∇log π_θ(a_t|s_t) * G_t]

    直觉理解：
    - 如果某个动作带来了高回报（G_t 大），就增加选择它的概率
    - 如果某个动作带来了低回报（G_t 小），就降低选择它的概率
    - log π 的梯度指向"增加该动作概率"的方向
    - 乘以 G_t 就是"按回报大小来调整"
=============================================================
"""

import os
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

# 设置中文字体
for font_name in ['WenQuanYi Micro Hei', 'Noto Sans CJK SC', 'SimHei', 'Microsoft YaHei']:
    try:
        matplotlib.font_manager.findfont(font_name, fallback_to_default=False)
        plt.rcParams['font.sans-serif'] = [font_name]
        break
    except ValueError:
        continue
plt.rcParams['axes.unicode_minus'] = False


class PolicyNetwork(nn.Module):
    """
    策略网络：输入状态，输出动作的概率分布

    与 DQN 的 Q 网络对比：
    - Q 网络输出 Q 值（任意实数），选最大的
    - 策略网络输出概率（0~1，和为1），按概率采样
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1),  # 输出概率分布（和为1）
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输出每个动作的概率"""
        return self.network(x)


class REINFORCEAgent:
    """
    REINFORCE 智能体

    特点：
    - 每个回合结束后才更新一次（蒙特卡洛方法）
    - 需要完整的回合数据来计算回报 G_t
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128,
                 lr: float = 1e-3, gamma: float = 0.99):
        self.gamma = gamma
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 策略网络
        self.policy = PolicyNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)

        # 存储一个回合的数据
        self.log_probs = []  # log π(a|s)
        self.rewards = []    # 每步奖励

    def select_action(self, state: np.ndarray) -> int:
        """
        根据策略网络选择动作

        与 ε-greedy 不同，这里直接按概率采样
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        # 获取动作概率分布
        probs = self.policy(state_tensor)

        # 创建分类分布并采样
        dist = Categorical(probs)
        action = dist.sample()

        # 记录 log 概率（训练时需要）
        self.log_probs.append(dist.log_prob(action))

        return action.item()

    def store_reward(self, reward: float):
        """记录当前步的奖励"""
        self.rewards.append(reward)

    def update(self):
        """
        回合结束后更新策略

        REINFORCE 的核心步骤：
        1. 计算每一步的折扣回报 G_t
        2. 计算策略梯度 loss
        3. 反向传播更新参数
        """
        # 1. 计算折扣回报 G_t（从后往前计算更高效）
        returns = []
        G = 0
        for r in reversed(self.rewards):
            G = r + self.gamma * G
            returns.insert(0, G)

        # 标准化回报（减均值除标准差）
        # 这是一个常用的技巧，可以降低方差，稳定训练
        returns = torch.FloatTensor(returns).to(self.device)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        # 2. 计算 loss = -Σ log π(a|s) * G_t
        # 注意负号：PyTorch 默认做梯度下降，加负号变成梯度上升
        policy_loss = []
        for log_prob, G_t in zip(self.log_probs, returns):
            policy_loss.append(-log_prob * G_t)

        loss = torch.stack(policy_loss).sum()

        # 3. 梯度更新
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 清空本回合数据
        self.log_probs.clear()
        self.rewards.clear()

        return loss.item()


def train_reinforce(num_episodes: int = 1000, max_steps: int = 500):
    """REINFORCE 训练主函数"""
    env = gym.make("CartPole-v1")

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = REINFORCEAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=128,
        lr=1e-3,
        gamma=0.99,
    )

    print("=" * 60)
    print("REINFORCE 策略梯度 — CartPole-v1")
    print("=" * 60)
    print(f"设备: {agent.device}")
    print()

    episode_rewards = []
    episode_losses = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0

        # 1. 跑完一整个回合
        for step in range(max_steps):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            agent.store_reward(reward)

            state = next_state
            total_reward += reward

            if terminated or truncated:
                break

        # 2. 回合结束后更新策略
        loss = agent.update()

        episode_rewards.append(total_reward)
        episode_losses.append(loss)

        # 打印进度
        if (episode + 1) % 50 == 0:
            recent = episode_rewards[-50:]
            avg = np.mean(recent)
            print(f"回合 {episode + 1:4d}/{num_episodes} | "
                  f"平均奖励: {avg:6.1f} | "
                  f"Loss: {loss:.4f}")

            if avg >= 475:
                print(f"\n环境已解决！")
                break

    env.close()
    return agent, episode_rewards, episode_losses


def plot_reinforce(rewards: list, losses: list, window: int = 50):
    """绘制训练曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 图1：奖励曲线
    ax1 = axes[0]
    ax1.plot(rewards, alpha=0.3, color='blue')
    if len(rewards) >= window:
        avg = np.convolve(rewards, np.ones(window) / window, mode='valid')
        ax1.plot(range(window - 1, len(rewards)), avg,
                 color='blue', linewidth=2, label=f"Moving Avg (w={window})")
    ax1.axhline(y=500, color='green', linestyle='--', alpha=0.5, label="Max Score")
    ax1.set_xlabel("Episode", fontsize=12)
    ax1.set_ylabel("Reward", fontsize=12)
    ax1.set_title("REINFORCE Training Reward", fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 图2：Loss 曲线
    ax2 = axes[1]
    ax2.plot(losses, alpha=0.3, color='red')
    if len(losses) >= window:
        avg_loss = np.convolve(losses, np.ones(window) / window, mode='valid')
        ax2.plot(range(window - 1, len(losses)), avg_loss,
                 color='red', linewidth=2)
    ax2.set_xlabel("Episode", fontsize=12)
    ax2.set_ylabel("Loss", fontsize=12)
    ax2.set_title("Policy Loss", fontsize=14)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reinforce_training.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n训练曲线已保存到 {save_path}")
    plt.show()


# =====================
# 主程序
# =====================
if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    # 训练
    agent, rewards, losses = train_reinforce(num_episodes=1000)

    # 评估
    print("\n" + "=" * 60)
    print("最终评估（20 回合）")
    print("=" * 60)

    env = gym.make("CartPole-v1")
    eval_rewards = []
    for _ in range(20):
        state, _ = env.reset()
        total_reward = 0
        done = False
        while not done:
            with torch.no_grad():
                state_t = torch.FloatTensor(state).unsqueeze(0)
                probs = agent.policy(state_t)
                action = probs.argmax(dim=1).item()  # 评估时选概率最大的
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated
        eval_rewards.append(total_reward)
    env.close()

    print(f"平均奖励: {np.mean(eval_rewards):.1f} ± {np.std(eval_rewards):.1f}")

    # 绘图
    plot_reinforce(rewards, losses)

    print("""
=== REINFORCE 训练完成！===

你学到了策略梯度方法的核心思想：
  ✓ 直接参数化策略 π_θ(a|s)，输出动作概率
  ✓ 用回报 G_t 加权 log 概率的梯度来更新策略
  ✓ 好的动作概率增大，差的动作概率减小

REINFORCE 的优缺点：
  优点：
    + 简单直观
    + 可以处理连续动作空间（DQN 不行）
    + 天然的随机策略（不需要 ε-greedy）

  缺点：
    - 方差大（一个回合的回报波动很大）
    - 必须等回合结束才能更新（效率低）
    - 训练不够稳定

下一章 → Actor-Critic 会解决这些缺点！
         运行 python 06_actor_critic/01_cartpole_a2c.py
""")
