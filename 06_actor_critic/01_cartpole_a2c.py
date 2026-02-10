"""
=============================================================
第六章：Actor-Critic — A2C 算法
=============================================================

Actor-Critic 结合了两大类方法的优点：
    - Actor（演员/策略网络）：决定在每个状态下该做什么动作 → 策略梯度
    - Critic（评论家/价值网络）：评估当前状态有多好 → 价值方法

回顾 REINFORCE 的问题：
    - 用完整回合的回报 G_t 来更新，方差很大
    - 比如两次相同的动作，因为后续轨迹不同，G_t 可能差很多
    - 导致训练不稳定

Actor-Critic 的解决方案 — 引入 Baseline：
    - 用 Critic 网络 V(s) 估计"状态的平均价值"
    - 优势函数 A(s,a) = Q(s,a) - V(s)
      ≈ r + γ*V(s') - V(s)  （TD 误差作为优势的估计）
    - 直觉：不是看"绝对回报有多高"，而是看"比预期好多少"

更新规则：
    Actor 更新：∇J = log π(a|s) * A(s,a)
        → 如果动作比预期好（A > 0），增加概率
        → 如果动作比预期差（A < 0），降低概率

    Critic 更新：最小化 TD 误差
        Loss = (r + γ*V(s') - V(s))²

A2C (Advantage Actor-Critic) 的完整算法：
    1. Actor 选择动作 a ~ π(a|s)
    2. 执行动作，获得 r, s'
    3. 计算 TD 误差：δ = r + γ*V(s') - V(s)
    4. 更新 Critic：最小化 δ²
    5. 更新 Actor：策略梯度 × δ
    6. 重复

与 REINFORCE 的关键区别：
    ┌──────────────┬────────────────────┬────────────────────┐
    │              │    REINFORCE        │    Actor-Critic    │
    ├──────────────┼────────────────────┼────────────────────┤
    │ 更新时机      │ 回合结束后          │ 每一步都可以更新   │
    │ 回报估计      │ 完整回报 G_t        │ TD 误差 δ         │
    │ 方差          │ 高                 │ 低（有 baseline）  │
    │ 偏差          │ 无偏               │ 有偏（bootstrapping）│
    │ 网络数量      │ 1个（策略）         │ 2个（策略+价值）   │
    └──────────────┴────────────────────┴────────────────────┘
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


class ActorCriticNetwork(nn.Module):
    """
    Actor-Critic 网络

    Actor 和 Critic 共享底层特征提取网络，各自有独立的输出头。
    共享网络的好处：
    - 减少参数量
    - 底层特征可以复用（状态表示对两者都有用）

    结构：
        输入(状态) → 共享隐藏层 → Actor头(动作概率)
                                 → Critic头(状态价值)
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()

        # 共享的特征提取网络
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Actor 头：输出动作概率
        self.actor_head = nn.Sequential(
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1),
        )

        # Critic 头：输出状态价值（标量）
        self.critic_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor):
        """
        前向传播

        返回：
            action_probs: 动作概率分布
            state_value: 状态价值 V(s)
        """
        shared_features = self.shared(x)
        action_probs = self.actor_head(shared_features)
        state_value = self.critic_head(shared_features)
        return action_probs, state_value


class A2CAgent:
    """
    A2C (Advantage Actor-Critic) 智能体
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128,
                 lr: float = 3e-4, gamma: float = 0.99, entropy_coef: float = 0.01,
                 value_coef: float = 0.5):
        """
        参数：
            lr: 学习率
            gamma: 折扣因子
            entropy_coef: 熵正则化系数（鼓励探索）
            value_coef: Critic loss 的权重
        """
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Actor-Critic 共享网络
        self.network = ActorCriticNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)

        # 存储一个回合的数据
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.entropies = []

    def select_action(self, state: np.ndarray) -> int:
        """选择动作并记录相关数据"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        # 同时获得动作概率和状态价值
        action_probs, state_value = self.network(state_tensor)

        # 采样动作
        dist = Categorical(action_probs)
        action = dist.sample()

        # 记录数据
        self.log_probs.append(dist.log_prob(action))
        self.values.append(state_value.squeeze())
        self.entropies.append(dist.entropy())  # 熵：衡量策略的随机程度

        return action.item()

    def store_reward(self, reward: float):
        """记录奖励"""
        self.rewards.append(reward)

    def update(self, next_state: np.ndarray = None, done: bool = True):
        """
        更新 Actor 和 Critic

        使用 n-step returns 来计算优势函数
        """
        # 计算折扣回报（从后往前）
        returns = []
        if done:
            R = 0
        else:
            # 如果回合没结束，用 Critic 估计剩余价值（bootstrapping）
            with torch.no_grad():
                state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
                _, R = self.network(state_tensor)
                R = R.squeeze().item()

        for r in reversed(self.rewards):
            R = r + self.gamma * R
            returns.insert(0, R)

        returns = torch.FloatTensor(returns).to(self.device)
        log_probs = torch.stack(self.log_probs)
        values = torch.stack(self.values)
        entropies = torch.stack(self.entropies)

        # 计算优势 A = G_t - V(s_t)
        advantages = returns - values.detach()

        # 标准化优势（稳定训练）
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # ===== 计算三部分 loss =====

        # 1. Actor loss：-log π(a|s) * A(s,a)
        #    负号因为我们要最大化期望回报，但优化器做的是最小化
        actor_loss = -(log_probs * advantages).mean()

        # 2. Critic loss：(G_t - V(s))²
        #    让 Critic 的预测更准确
        critic_loss = nn.MSELoss()(values, returns)

        # 3. 熵正则化：鼓励探索
        #    熵越大 → 策略越随机 → 探索越多
        #    加上负号是因为我们要最大化熵（但 loss 是要最小化的）
        entropy_loss = -entropies.mean()

        # 总 loss = Actor loss + 价值系数 * Critic loss + 熵系数 * 熵 loss
        total_loss = (actor_loss
                      + self.value_coef * critic_loss
                      + self.entropy_coef * entropy_loss)

        # 梯度更新
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=0.5)
        self.optimizer.step()

        # 清空缓存
        self.log_probs.clear()
        self.values.clear()
        self.rewards.clear()
        self.entropies.clear()

        return {
            'total_loss': total_loss.item(),
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item(),
            'entropy': -entropy_loss.item(),  # 恢复正号
        }


def train_a2c(num_episodes: int = 1000, max_steps: int = 500):
    """A2C 训练主函数"""
    env = gym.make("CartPole-v1")

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = A2CAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=128,
        lr=3e-4,
        gamma=0.99,
        entropy_coef=0.01,
        value_coef=0.5,
    )

    print("=" * 60)
    print("A2C (Advantage Actor-Critic) — CartPole-v1")
    print("=" * 60)
    print(f"设备: {agent.device}")
    print()

    episode_rewards = []
    actor_losses = []
    critic_losses = []
    entropies = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0

        for step in range(max_steps):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            agent.store_reward(reward)

            state = next_state
            total_reward += reward

            if terminated or truncated:
                break

        # 回合结束，更新网络
        info = agent.update(next_state=state, done=(terminated or truncated))

        episode_rewards.append(total_reward)
        actor_losses.append(info['actor_loss'])
        critic_losses.append(info['critic_loss'])
        entropies.append(info['entropy'])

        # 打印进度
        if (episode + 1) % 50 == 0:
            recent = episode_rewards[-50:]
            avg = np.mean(recent)
            print(f"回合 {episode + 1:4d}/{num_episodes} | "
                  f"平均奖励: {avg:6.1f} | "
                  f"Actor Loss: {info['actor_loss']:.4f} | "
                  f"Critic Loss: {info['critic_loss']:.4f} | "
                  f"Entropy: {info['entropy']:.4f}")

            if avg >= 475:
                print(f"\n环境已解决！")
                break

    env.close()
    return agent, episode_rewards, actor_losses, critic_losses, entropies


def plot_a2c(rewards, actor_losses, critic_losses, entropies, window=50):
    """绘制 A2C 训练曲线"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 图1：奖励曲线
    ax = axes[0, 0]
    ax.plot(rewards, alpha=0.3, color='blue')
    if len(rewards) >= window:
        avg = np.convolve(rewards, np.ones(window) / window, mode='valid')
        ax.plot(range(window - 1, len(rewards)), avg,
                color='blue', linewidth=2, label=f"Moving Avg (w={window})")
    ax.axhline(y=500, color='green', linestyle='--', alpha=0.5, label="Max Score")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.set_title("A2C Training Reward")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 图2：Actor Loss
    ax = axes[0, 1]
    ax.plot(actor_losses, alpha=0.3, color='red')
    if len(actor_losses) >= window:
        avg = np.convolve(actor_losses, np.ones(window) / window, mode='valid')
        ax.plot(range(window - 1, len(actor_losses)), avg,
                color='red', linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Actor Loss")
    ax.set_title("Actor (Policy) Loss")
    ax.grid(True, alpha=0.3)

    # 图3：Critic Loss
    ax = axes[1, 0]
    ax.plot(critic_losses, alpha=0.3, color='purple')
    if len(critic_losses) >= window:
        avg = np.convolve(critic_losses, np.ones(window) / window, mode='valid')
        ax.plot(range(window - 1, len(critic_losses)), avg,
                color='purple', linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Critic Loss")
    ax.set_title("Critic (Value) Loss")
    ax.grid(True, alpha=0.3)

    # 图4：策略熵
    ax = axes[1, 1]
    ax.plot(entropies, alpha=0.3, color='orange')
    if len(entropies) >= window:
        avg = np.convolve(entropies, np.ones(window) / window, mode='valid')
        ax.plot(range(window - 1, len(entropies)), avg,
                color='orange', linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Entropy")
    ax.set_title("Policy Entropy (exploration)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "a2c_training.png")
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
    agent, rewards, actor_losses, critic_losses, entropies = train_a2c(
        num_episodes=1000
    )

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
                probs, _ = agent.network(state_t)
                action = probs.argmax(dim=1).item()
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated
        eval_rewards.append(total_reward)
    env.close()

    print(f"平均奖励: {np.mean(eval_rewards):.1f} ± {np.std(eval_rewards):.1f}")

    # 绘图
    plot_a2c(rewards, actor_losses, critic_losses, entropies)

    print("""
=== A2C 训练完成！全部六章学习结束！===

恭喜你完成了强化学习入门的全部内容！

回顾你学到的算法：
  ┌─────────────────────────────────────────────────────────┐
  │ 章节  │ 算法           │ 类型           │ 关键特点       │
  ├───────┼────────────────┼────────────────┼────────────────┤
  │ 02    │ Q-Learning     │ 表格+Off-policy │ Q表, 贝尔曼方程 │
  │ 03    │ SARSA          │ 表格+On-policy  │ 更保守的策略    │
  │ 04    │ DQN            │ 深度+Off-policy │ 神经网络逼近Q   │
  │ 05    │ REINFORCE      │ 策略梯度        │ 直接优化策略    │
  │ 06    │ A2C            │ Actor-Critic    │ 两种方法的结合  │
  └───────┴────────────────┴────────────────┴────────────────┘

进阶方向建议：
  1. PPO (Proximal Policy Optimization) — 目前最流行的 RL 算法
  2. SAC (Soft Actor-Critic) — 连续控制的 SOTA
  3. 多智能体强化学习 (MARL)
  4. 模型基础的 RL (Model-based RL)
  5. 在 Atari 游戏、MuJoCo 等更复杂的环境上实验

推荐资源：
  - Sutton & Berta 《Reinforcement Learning: An Introduction》
  - David Silver 的 RL 课程 (UCL)
  - OpenAI Spinning Up (spinningup.openai.com)
  - Stable-Baselines3 库 (已经实现了常用算法)
""")
