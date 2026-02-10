"""
=============================================================
第一章（2/2）：随机策略智能体 — 建立性能基线
=============================================================

在学习任何强化学习算法之前，我们先看看"不学习"的表现如何。
随机策略（Random Policy）就是每一步都随机选择动作，不做任何学习。

为什么要看随机策略？
    - 它是最简单的"策略"，作为性能基线（baseline）
    - 后续学到的算法，至少应该比随机策略好
    - 帮助你理解不同环境的难度

本脚本将：
    1. 在 CartPole-v1 上运行 100 个回合的随机策略
    2. 统计每个回合的奖励（即坚持了多少步）
    3. 用 Matplotlib 画出奖励分布图

思考题：
    - CartPole 的最高分是 500（坚持 500 步），随机策略能得多少分？
    - 如果我们有一个"聪明"的策略，应该能稳定拿到接近 500 分
=============================================================
"""

import os
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

# 设置中文字体（解决 Matplotlib 中文显示为方块/警告的问题）
# 优先使用文泉驿微米黑，如果没有则回退到 sans-serif
for font_name in ['WenQuanYi Micro Hei', 'Noto Sans CJK SC', 'SimHei', 'Microsoft YaHei']:
    try:
        matplotlib.font_manager.findfont(font_name, fallback_to_default=False)
        plt.rcParams['font.sans-serif'] = [font_name]
        break
    except ValueError:
        continue
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题


def run_random_agent(env_name: str, num_episodes: int = 100, seed: int = 42):
    """
    用随机策略运行多个回合，收集每个回合的奖励

    参数：
        env_name: 环境名称
        num_episodes: 运行多少个回合
        seed: 随机种子（保证可复现）

    返回：
        rewards: 每个回合的累积奖励列表
    """
    # 创建环境（不需要可视化，所以不设 render_mode）
    env = gym.make(env_name)

    rewards = []  # 存储每个回合的总奖励

    for episode in range(num_episodes):
        # 每个回合开始时重置环境
        observation, info = env.reset(seed=seed + episode)
        total_reward = 0
        done = False

        while not done:
            # 随机策略：从动作空间中随机采样一个动作
            action = env.action_space.sample()

            # 执行动作
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

        rewards.append(total_reward)

        # 每 20 个回合打印一次进度
        if (episode + 1) % 20 == 0:
            avg = np.mean(rewards[-20:])
            print(f"回合 {episode + 1:3d}/{num_episodes} | "
                  f"最近 20 回合平均奖励: {avg:.1f}")

    env.close()
    return rewards


def plot_rewards(rewards: list, env_name: str):
    """
    可视化奖励分布

    画两张图：
    1. 每个回合的奖励（散点图 + 滑动平均线）
    2. 奖励的分布直方图
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- 图1：每回合的奖励 ---
    ax1 = axes[0]
    episodes = range(1, len(rewards) + 1)
    ax1.scatter(episodes, rewards, alpha=0.5, s=20, label="每回合奖励")

    # 计算滑动平均（窗口大小为10）
    window = 10
    if len(rewards) >= window:
        moving_avg = np.convolve(rewards, np.ones(window) / window, mode='valid')
        ax1.plot(range(window, len(rewards) + 1), moving_avg,
                 color='red', linewidth=2, label=f"滑动平均 (窗口={window})")

    ax1.set_xlabel("回合", fontsize=12)
    ax1.set_ylabel("累积奖励", fontsize=12)
    ax1.set_title(f"随机策略 — {env_name}", fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # --- 图2：奖励分布 ---
    ax2 = axes[1]
    ax2.hist(rewards, bins=20, edgecolor='black', alpha=0.7)
    ax2.axvline(np.mean(rewards), color='red', linestyle='--',
                linewidth=2, label=f"平均值: {np.mean(rewards):.1f}")
    ax2.set_xlabel("累积奖励", fontsize=12)
    ax2.set_ylabel("出现次数", fontsize=12)
    ax2.set_title("奖励分布", fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "random_agent_results.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n图表已保存到 {save_path}")
    plt.show()


# =====================
# 主程序
# =====================
if __name__ == "__main__":
    env_name = "CartPole-v1"
    num_episodes = 100

    print("=" * 50)
    print(f"随机策略智能体 — {env_name}")
    print(f"运行 {num_episodes} 个回合")
    print("=" * 50)
    print()

    # 运行随机策略
    rewards = run_random_agent(env_name, num_episodes)

    # 打印统计信息
    print("\n" + "=" * 50)
    print("统计结果")
    print("=" * 50)
    print(f"平均奖励: {np.mean(rewards):.1f} ± {np.std(rewards):.1f}")
    print(f"最高奖励: {np.max(rewards):.0f}")
    print(f"最低奖励: {np.min(rewards):.0f}")
    print(f"中位数:   {np.median(rewards):.0f}")
    print(f"\nCartPole-v1 的满分是 500 步")
    print(f"随机策略平均只能坚持 {np.mean(rewards):.0f} 步，还有很大提升空间！")

    # 绘制图表
    plot_rewards(rewards, env_name)

    print("""
=== 本章学习完成！===

你现在了解了：
  ✓ 强化学习的基本概念：环境、状态、动作、奖励
  ✓ Gymnasium 库的基本用法：make, reset, step, close
  ✓ 随机策略的表现：大约 20-30 步（满分 500）

下一章我们将学习 Q-Learning 算法，让智能体真正"学习"起来！
→ 运行 python 02_q_learning/01_frozen_lake.py
""")
