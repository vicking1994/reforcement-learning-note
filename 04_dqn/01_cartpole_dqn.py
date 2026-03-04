"""
=============================================================
第四章（主脚本）：DQN 在 CartPole 上的训练
=============================================================

本脚本使用 DQN（Deep Q-Network）来解决 CartPole-v1。

回顾：
    - 第二章我们用 Q 表解决了 FrozenLake（16个状态）和 Taxi（500个状态）
    - CartPole 的状态是 4 个连续浮点数，状态空间是无限的
    - 因此我们用神经网络来逼近 Q 函数

训练流程：
    1. 智能体在环境中执行 ε-greedy 策略
    2. 将每一步的经验 (s, a, r, s', done) 存入回放缓冲区
    3. 从缓冲区随机采样一批数据，计算 loss 并更新网络
    4. 定期将在线网络参数复制到目标网络
    5. 逐渐降低 ε，减少探索
    6. 重复直到智能体学会稳定控制杆子

预期结果：
    - 训练约 200-400 回合后，智能体应该能稳定得到 500 分（满分）
    - 比随机策略（约 20 分）提升了约 25 倍！
=============================================================
"""

import os
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import torch

# 设置中文字体
for font_name in ['WenQuanYi Micro Hei', 'Noto Sans CJK SC', 'SimHei', 'Microsoft YaHei']:
    try:
        matplotlib.font_manager.findfont(font_name, fallback_to_default=False)
        plt.rcParams['font.sans-serif'] = [font_name]
        break
    except ValueError:
        continue
plt.rcParams['axes.unicode_minus'] = False

# 导入我们封装好的 DQN 智能体
from dqn_agent import DQNAgent


# =====================
# 超参数
# =====================
NUM_EPISODES = 3000        # 训练回合数
MAX_STEPS = 500           # 每回合最大步数（CartPole-v1 上限就是500）
EVAL_EVERY = 50           # 每隔多少回合评估一次
SOLVED_REWARD = 475       # 连续达到此奖励认为"解决"了

# DQN 智能体参数
HIDDEN_DIM = 128          # 隐藏层大小
LEARNING_RATE = 1e-3      # 学习率
GAMMA = 0.99              # 折扣因子
EPSILON_START = 1.0       # 初始探索率
EPSILON_END = 0.01        # 最终探索率
EPSILON_DECAY = 0.997     # 探索率衰减（每回合乘以此值）
BUFFER_SIZE = 10000       # 经验回放容量
BATCH_SIZE = 128           # 训练批次大小
TARGET_UPDATE = 10        # 目标网络更新频率（每 N 回合）

# 模型保存路径（训练结束后写入）
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(MODEL_DIR, "cartpole_dqn.pth")


def train():
    """DQN 训练主函数"""
    # 创建环境
    env = gym.make("CartPole-v1")

    # 获取状态和动作维度
    state_dim = env.observation_space.shape[0]  # 4
    action_dim = env.action_space.n              # 2

    print("=" * 60)
    print("DQN 训练 — CartPole-v1")
    print("=" * 60)
    print(f"状态维度: {state_dim} (小车位置, 小车速度, 杆角度, 杆角速度)")
    print(f"动作数量: {action_dim} (左推, 右推)")
    print(f"设备: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
    print()

    # 创建 DQN 智能体
    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=HIDDEN_DIM,
        lr=LEARNING_RATE,
        gamma=GAMMA,
        epsilon_start=EPSILON_START,
        epsilon_end=EPSILON_END,
        epsilon_decay=EPSILON_DECAY,
        buffer_size=BUFFER_SIZE,
        batch_size=BATCH_SIZE,
        target_update_freq=TARGET_UPDATE,
    )

    # 记录训练数据
    episode_rewards = []
    episode_losses = []
    best_avg_reward = -float('inf')

    for episode in range(NUM_EPISODES):
        state, _ = env.reset()
        total_reward = 0
        losses = []

        for step in range(MAX_STEPS):
            # 1. 选择动作（ε-greedy）
            action = agent.select_action(state)

            # 2. 执行动作
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # 3. 存储经验
            agent.store_experience(state, action, reward, next_state, float(done))

            # 4. 训练一步（从经验回放中采样并更新）
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)

            state = next_state
            total_reward += reward

            if done:
                break

        # 回合结束处理（衰减 ε，可能更新目标网络）
        agent.end_episode()

        episode_rewards.append(total_reward)
        avg_loss = np.mean(losses) if losses else 0
        episode_losses.append(avg_loss)

        # 定期打印进度
        if (episode + 1) % EVAL_EVERY == 0:
            recent_rewards = episode_rewards[-EVAL_EVERY:]
            avg_reward = np.mean(recent_rewards)
            print(f"回合 {episode + 1:4d}/{NUM_EPISODES} | "
                  f"平均奖励: {avg_reward:6.1f} | "
                  f"Loss: {avg_loss:.4f} | "
                  f"ε: {agent.epsilon:.3f}")

            # 检查是否"解决"了
            if avg_reward >= SOLVED_REWARD:
                print(f"\n环境已解决！连续 {EVAL_EVERY} 回合平均奖励 >= {SOLVED_REWARD}")
                break

            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward

    env.close()
    return agent, episode_rewards, episode_losses


def save_model(agent: DQNAgent, path: str = None):
    """保存 DQN 模型及构建智能体所需的配置到文件"""
    path = path or MODEL_PATH
    state_dim = agent.q_network.network[0].in_features
    action_dim = agent.q_network.network[-1].out_features
    hidden_dim = agent.q_network.network[0].out_features
    torch.save({
        "q_network_state_dict": agent.q_network.state_dict(),
        "state_dim": state_dim,
        "action_dim": action_dim,
        "hidden_dim": hidden_dim,
    }, path)
    print(f"模型已保存到 {path}")
    return path


def evaluate(agent: DQNAgent, num_episodes: int = 20):
    """评估训练好的智能体"""
    env = gym.make("CartPole-v1")
    rewards = []

    # 评估时不探索
    original_epsilon = agent.epsilon
    agent.epsilon = 0

    for _ in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            action = agent.select_action(state)
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated

        rewards.append(total_reward)

    agent.epsilon = original_epsilon
    env.close()
    return rewards


def plot_dqn_training(rewards: list, losses: list, window: int = 20):
    """绘制 DQN 训练曲线"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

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
    ax1.set_title("DQN Training Reward", fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 图2：Loss 曲线
    ax2 = axes[1]
    ax2.plot(losses, alpha=0.5, color='red')
    if len(losses) >= window:
        avg_loss = np.convolve(losses, np.ones(window) / window, mode='valid')
        ax2.plot(range(window - 1, len(losses)), avg_loss,
                 color='red', linewidth=2)
    ax2.set_xlabel("Episode", fontsize=12)
    ax2.set_ylabel("Loss", fontsize=12)
    ax2.set_title("Training Loss", fontsize=14)
    ax2.grid(True, alpha=0.3)

    # 图3：Epsilon 衰减
    ax3 = axes[2]
    epsilons = [max(EPSILON_END, EPSILON_START * (EPSILON_DECAY ** i))
                for i in range(len(rewards))]
    ax3.plot(epsilons, color='orange', linewidth=2)
    ax3.set_xlabel("Episode", fontsize=12)
    ax3.set_ylabel("Epsilon", fontsize=12)
    ax3.set_title("Exploration Rate", fontsize=14)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dqn_training.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n训练曲线已保存到 {save_path}")
    plt.show()


# =====================
# 主程序
# =====================
if __name__ == "__main__":
    # 设置随机种子（可复现）
    torch.manual_seed(42)
    np.random.seed(42)

    # 训练
    agent, rewards, losses = train()

    # 保存模型到文件
    save_model(agent)

    # 评估
    print("\n" + "=" * 60)
    print("最终评估（20 回合，无探索）")
    print("=" * 60)
    eval_rewards = evaluate(agent, num_episodes=20)
    print(f"平均奖励: {np.mean(eval_rewards):.1f} ± {np.std(eval_rewards):.1f}")
    print(f"最高奖励: {np.max(eval_rewards):.0f}")
    print(f"最低奖励: {np.min(eval_rewards):.0f}")

    # 绘制训练曲线
    plot_dqn_training(rewards, losses)

    print("""
=== DQN 训练完成！===

你学到了 DQN 的三个关键创新：
  ✓ 神经网络逼近 Q 函数：处理连续/高维状态空间
  ✓ 经验回放：打破数据关联性，稳定训练
  ✓ 目标网络：避免"移动目标"问题

DQN 是从表格型方法到深度方法的重要跨越：
  Q 表 → 神经网络
  有限状态 → 连续状态
  简单环境 → 复杂环境

下一章 → 运行 python 05_policy_gradient/01_cartpole_reinforce.py
         学习另一大类方法：策略梯度
""")
