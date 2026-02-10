"""
=============================================================
第二章（2/2）：Q-Learning 算法 — Taxi-v3 环境
=============================================================

本脚本在另一个经典环境 Taxi-v3 上再次实现 Q-Learning，
帮助你巩固理解并看到 Q-Learning 在不同环境中的应用。

Taxi-v3 环境说明：
    - 5×5 的网格世界，出租车需要接送乘客
    - 有 4 个指定位置（R, G, Y, B），乘客在其中一个位置等待
    - 出租车需要：1) 开到乘客位置  2) 接上乘客  3) 送到目的地  4) 放下乘客

    状态空间：500 个离散状态
        - 出租车位置（5×5 = 25）
        - 乘客位置（4个位置 + 在车上 = 5）
        - 目的地（4个位置）
        - 总共：25 × 5 × 4 = 500

    动作空间：6 个动作
        - 0=南, 1=北, 2=东, 3=西, 4=接乘客, 5=放乘客

    奖励：
        - 成功送达：+20
        - 每一步：-1（鼓励快速完成）
        - 非法接/放乘客：-10

    与 FrozenLake 的区别：
        - 状态空间更大（500 vs 16）
        - 奖励更丰富（不只是 0 和 1）
        - 没有随机性（动作执行是确定的）
=============================================================
"""

import os
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

# 设置中文字体
for font_name in ['WenQuanYi Micro Hei', 'Noto Sans CJK SC', 'SimHei', 'Microsoft YaHei']:
    try:
        matplotlib.font_manager.findfont(font_name, fallback_to_default=False)
        plt.rcParams['font.sans-serif'] = [font_name]
        break
    except ValueError:
        continue
plt.rcParams['axes.unicode_minus'] = False


# =====================
# 超参数
# =====================
LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.99
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.0005  # Taxi 需要更多探索，衰减更慢
NUM_EPISODES = 5000
MAX_STEPS = 200
EVAL_EVERY = 500


def train_q_learning_taxi(env, num_episodes: int, max_steps: int):
    """
    在 Taxi 环境上训练 Q-Learning
    """
    n_states = env.observation_space.n    # 500
    n_actions = env.action_space.n        # 6

    # 初始化 Q 表
    q_table = np.zeros((n_states, n_actions))

    rewards_per_episode = []
    steps_per_episode = []
    epsilon = EPSILON_START

    print(f"状态数: {n_states}, 动作数: {n_actions}")
    print(f"Q 表形状: {q_table.shape}")
    print()

    for episode in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0

        for step in range(max_steps):
            # ε-greedy 选择动作
            if np.random.random() < epsilon:
                action = np.random.randint(n_actions)
            else:
                action = np.argmax(q_table[state])

            # 执行动作
            new_state, reward, terminated, truncated, _ = env.step(action)

            # Q-Learning 更新
            best_next_q = np.max(q_table[new_state])
            td_target = reward + DISCOUNT_FACTOR * best_next_q * (1 - terminated)
            q_table[state, action] += LEARNING_RATE * (td_target - q_table[state, action])

            state = new_state
            total_reward += reward

            if terminated or truncated:
                break

        rewards_per_episode.append(total_reward)
        steps_per_episode.append(step + 1)
        epsilon = max(EPSILON_END, epsilon - EPSILON_DECAY)

        if (episode + 1) % EVAL_EVERY == 0:
            recent = rewards_per_episode[-EVAL_EVERY:]
            recent_steps = steps_per_episode[-EVAL_EVERY:]
            print(f"回合 {episode + 1:5d}/{num_episodes} | "
                  f"平均奖励: {np.mean(recent):7.1f} | "
                  f"平均步数: {np.mean(recent_steps):5.1f} | "
                  f"ε: {epsilon:.3f}")

    return q_table, rewards_per_episode, steps_per_episode


def evaluate_taxi(env, q_table: np.ndarray, num_episodes: int = 100):
    """评估训练好的出租车策略"""
    total_rewards = []
    total_steps = []

    for _ in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        steps = 0
        done = False

        while not done:
            action = np.argmax(q_table[state])
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            steps += 1
            done = terminated or truncated

        total_rewards.append(episode_reward)
        total_steps.append(steps)

    return total_rewards, total_steps


def demo_taxi(env_render, q_table: np.ndarray):
    """展示训练好的出租车完成一次任务"""
    state, _ = env_render.reset()
    total_reward = 0
    steps = 0
    done = False

    print("\n出租车执行任务中...")
    while not done:
        action = np.argmax(q_table[state])
        action_names = ["南↓", "北↑", "东→", "西←", "接客", "送客"]
        state, reward, terminated, truncated, _ = env_render.step(action)
        total_reward += reward
        steps += 1
        done = terminated or truncated

    print(f"任务完成！总步数: {steps}, 总奖励: {total_reward}")
    return total_reward


def plot_training_taxi(rewards: list, steps: list, window: int = 100):
    """绘制 Taxi 训练曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 图1：奖励曲线
    if len(rewards) >= window:
        avg_rewards = np.convolve(rewards, np.ones(window) / window, mode='valid')
        axes[0].plot(avg_rewards, linewidth=1.5)
    axes[0].set_xlabel("Episode", fontsize=12)
    axes[0].set_ylabel("Average Reward", fontsize=12)
    axes[0].set_title(f"Q-Learning on Taxi-v3 (window={window})", fontsize=14)
    axes[0].grid(True, alpha=0.3)

    # 图2：步数曲线
    if len(steps) >= window:
        avg_steps = np.convolve(steps, np.ones(window) / window, mode='valid')
        axes[1].plot(avg_steps, linewidth=1.5, color='green')
    axes[1].set_xlabel("Episode", fontsize=12)
    axes[1].set_ylabel("Average Steps", fontsize=12)
    axes[1].set_title("Steps per Episode", fontsize=14)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "taxi_training.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n训练曲线已保存到 {save_path}")
    plt.show()


# =====================
# 主程序
# =====================
if __name__ == "__main__":
    print("=" * 50)
    print("Q-Learning — Taxi-v3")
    print("=" * 50)

    # 创建训练环境
    env = gym.make("Taxi-v3")

    # 训练
    print("\n开始训练...")
    q_table, rewards, steps = train_q_learning_taxi(env, NUM_EPISODES, MAX_STEPS)
    env.close()

    # 评估
    eval_env = gym.make("Taxi-v3")
    eval_rewards, eval_steps = evaluate_taxi(eval_env, q_table, num_episodes=1000)
    eval_env.close()

    print(f"\n最终策略评估（1000 回合）：")
    print(f"  平均奖励: {np.mean(eval_rewards):.1f} ± {np.std(eval_rewards):.1f}")
    print(f"  平均步数: {np.mean(eval_steps):.1f} ± {np.std(eval_steps):.1f}")

    # 演示一次（带渲染）
    demo_env = gym.make("Taxi-v3", render_mode="ansi")
    demo_taxi(demo_env, q_table)
    demo_env.close()

    # 绘制曲线
    plot_training_taxi(rewards, steps)

    print("""
=== Q-Learning on Taxi 完成！===

对比两个环境的 Q-Learning 经验：
  FrozenLake：16 个状态，奖励稀疏（只有到达目标才有奖励），冰面打滑
  Taxi：500 个状态，奖励密集（每步 -1，成功 +20），动作确定

你应该注意到：
  ✓ 状态空间越大，Q 表越大，需要更多训练回合
  ✓ 密集奖励比稀疏奖励更容易学习
  ✓ 随机性（打滑）会降低策略的可靠性

下一章 → 运行 python 03_sarsa/01_cliff_walking.py 学习 SARSA 算法
""")
