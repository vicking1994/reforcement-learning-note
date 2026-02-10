"""
=============================================================
第三章：SARSA 算法 — CliffWalking 环境对比实验
=============================================================

SARSA 与 Q-Learning 的对比

SARSA (State-Action-Reward-State-Action):
    Q(s, a) ← Q(s, a) + α * [r + γ * Q(s', a') - Q(s, a)]
                                         ↑
                                    实际采取的动作 a'

Q-Learning:
    Q(s, a) ← Q(s, a) + α * [r + γ * max_a' Q(s', a') - Q(s, a)]
                                         ↑
                                    最优动作（不管实际执行什么）

关键区别：
    - Q-Learning 是 Off-policy（离线策略）：
      更新时用的是 max Q(s', a')，即假设未来会走最优路径
      实际执行时可能因为 ε-greedy 走了其他路径
      → 更"乐观"，倾向于找到最短路径（但可能靠近危险区域）

    - SARSA 是 On-policy（在线策略）：
      更新时用的是实际执行的动作 a' 对应的 Q(s', a')
      如果 ε-greedy 探索时走错了，这个"错误"会被考虑进去
      → 更"保守"，倾向于找到更安全的路径

CliffWalking 环境：
    这个环境完美展示了两种算法的差异！

    ┌───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┐
    │   │   │   │   │   │   │   │   │   │   │   │   │
    ├───┼───┼───┼───┼───┼───┼───┼───┼───┼───┼───┼───┤
    │   │   │   │   │   │   │   │   │   │   │   │   │
    ├───┼───┼───┼───┼───┼───┼───┼───┼───┼───┼───┼───┤
    │   │   │   │   │   │   │   │   │   │   │   │   │
    ├───┼───┼───┼───┼───┼───┼───┼───┼───┼───┼───┼───┤
    │ S │ C │ C │ C │ C │ C │ C │ C │ C │ C │ C │ G │
    └───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┘

    S = 起点（左下角），G = 目标（右下角）
    C = 悬崖（掉下去回到起点，奖励 -100）
    其他格子：每步奖励 -1

    Q-Learning 会学到沿悬崖边走的最短路径（但探索时经常掉下去）
    SARSA 会学到绕远但更安全的路径（避开悬崖）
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
EPSILON = 0.1            # 固定 ε（为了更好地对比两个算法）
NUM_EPISODES = 500
MAX_STEPS = 200


def sarsa(env, num_episodes: int, max_steps: int, alpha: float,
          gamma: float, epsilon: float):
    """
    SARSA 算法实现

    与 Q-Learning 的核心区别在于更新规则：
    SARSA 使用实际采取的下一个动作来更新，而不是最优动作
    """
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    q_table = np.zeros((n_states, n_actions))
    rewards_per_episode = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        # SARSA 需要在循环开始前就选好第一个动作
        if np.random.random() < epsilon:
            action = np.random.randint(n_actions)
        else:
            action = np.argmax(q_table[state])

        total_reward = 0

        for step in range(max_steps):
            # 1. 执行当前动作
            new_state, reward, terminated, truncated, _ = env.step(action)

            # 2. 用 ε-greedy 选择下一个动作 a'（这是 SARSA 的关键！）
            if np.random.random() < epsilon:
                new_action = np.random.randint(n_actions)
            else:
                new_action = np.argmax(q_table[new_state])

            # 3. SARSA 更新：用实际的 Q(s', a') 而不是 max Q(s', a')
            # Q(s,a) ← Q(s,a) + α * [r + γ * Q(s',a') - Q(s,a)]
            td_target = reward + gamma * q_table[new_state, new_action] * (1 - terminated)
            q_table[state, action] += alpha * (td_target - q_table[state, action])

            # 4. 状态和动作都要更新
            state = new_state
            action = new_action  # ← SARSA 独有：下一步用的就是这个动作
            total_reward += reward

            if terminated or truncated:
                break

        rewards_per_episode.append(total_reward)

    return q_table, rewards_per_episode


def q_learning(env, num_episodes: int, max_steps: int, alpha: float,
               gamma: float, epsilon: float):
    """
    Q-Learning 算法实现（用于对比）
    """
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    q_table = np.zeros((n_states, n_actions))
    rewards_per_episode = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0

        for step in range(max_steps):
            # ε-greedy 选择动作
            if np.random.random() < epsilon:
                action = np.random.randint(n_actions)
            else:
                action = np.argmax(q_table[state])

            new_state, reward, terminated, truncated, _ = env.step(action)

            # Q-Learning 更新：用 max Q(s', a')
            best_next_q = np.max(q_table[new_state])
            td_target = reward + gamma * best_next_q * (1 - terminated)
            q_table[state, action] += alpha * (td_target - q_table[state, action])

            state = new_state
            total_reward += reward

            if terminated or truncated:
                break

        rewards_per_episode.append(total_reward)

    return q_table, rewards_per_episode


def extract_policy_path(q_table: np.ndarray, env):
    """
    从 Q 表中提取策略路径（从起点到目标）
    """
    state, _ = env.reset()
    path = [state]
    done = False
    max_steps = 50  # 防止无限循环

    for _ in range(max_steps):
        action = np.argmax(q_table[state])
        state, _, terminated, truncated, _ = env.step(action)
        path.append(state)
        if terminated or truncated:
            break

    return path


def visualize_policy(q_table: np.ndarray, title: str, rows: int = 4, cols: int = 12):
    """可视化策略（在网格上显示方向箭头）"""
    arrows = ["↓", "→", "↑", "←"]  # CliffWalking 的动作方向
    print(f"\n{title} 的策略:")
    print("─" * (cols * 4 + 1))
    for r in range(rows):
        row_str = "│"
        for c in range(cols):
            state = r * cols + c
            if r == 3 and 0 < c < 11:  # 悬崖
                row_str += " C │"
            elif r == 3 and c == 0:  # 起点
                row_str += " S │"
            elif r == 3 and c == 11:  # 目标
                row_str += " G │"
            else:
                best_action = np.argmax(q_table[state])
                row_str += f" {arrows[best_action]} │"
        print(row_str)
        print("─" * (cols * 4 + 1))


def plot_comparison(sarsa_rewards: list, ql_rewards: list, window: int = 10):
    """绘制 SARSA vs Q-Learning 对比图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 图1：奖励曲线对比
    ax1 = axes[0]
    if len(sarsa_rewards) >= window:
        sarsa_avg = np.convolve(sarsa_rewards, np.ones(window) / window, mode='valid')
        ql_avg = np.convolve(ql_rewards, np.ones(window) / window, mode='valid')
        ax1.plot(sarsa_avg, label="SARSA (on-policy)", linewidth=2)
        ax1.plot(ql_avg, label="Q-Learning (off-policy)", linewidth=2)
    ax1.set_xlabel("Episode", fontsize=12)
    ax1.set_ylabel("Sum of Rewards", fontsize=12)
    ax1.set_title("SARSA vs Q-Learning on CliffWalking", fontsize=14)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # 图2：累积奖励箱线图
    ax2 = axes[1]
    # 取最后100个回合的数据
    last_n = 100
    sarsa_last = sarsa_rewards[-last_n:]
    ql_last = ql_rewards[-last_n:]
    bp = ax2.boxplot([sarsa_last, ql_last], labels=["SARSA", "Q-Learning"])
    ax2.set_ylabel("Sum of Rewards", fontsize=12)
    ax2.set_title(f"Last {last_n} Episodes Comparison", fontsize=14)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cliff_walking_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n对比图已保存到 {save_path}")
    plt.show()


# =====================
# 主程序
# =====================
if __name__ == "__main__":
    print("=" * 60)
    print("SARSA vs Q-Learning — CliffWalking 对比实验")
    print("=" * 60)

    # 运行多次取平均（减少随机性影响）
    num_runs = 10
    all_sarsa_rewards = np.zeros(NUM_EPISODES)
    all_ql_rewards = np.zeros(NUM_EPISODES)

    print(f"\n运行 {num_runs} 次实验取平均...")

    for run in range(num_runs):
        # SARSA
        env_sarsa = gym.make("CliffWalking-v0")
        _, sarsa_rewards = sarsa(env_sarsa, NUM_EPISODES, MAX_STEPS,
                                 LEARNING_RATE, DISCOUNT_FACTOR, EPSILON)
        env_sarsa.close()

        # Q-Learning
        env_ql = gym.make("CliffWalking-v0")
        _, ql_rewards = q_learning(env_ql, NUM_EPISODES, MAX_STEPS,
                                    LEARNING_RATE, DISCOUNT_FACTOR, EPSILON)
        env_ql.close()

        all_sarsa_rewards += np.array(sarsa_rewards)
        all_ql_rewards += np.array(ql_rewards)

        print(f"  第 {run + 1}/{num_runs} 次完成")

    all_sarsa_rewards /= num_runs
    all_ql_rewards /= num_runs

    # 打印最终结果
    print(f"\n{'='*60}")
    print("实验结果（最后 100 回合平均）")
    print(f"{'='*60}")
    print(f"SARSA:      平均奖励 = {np.mean(all_sarsa_rewards[-100:]):.1f}")
    print(f"Q-Learning: 平均奖励 = {np.mean(all_ql_rewards[-100:]):.1f}")

    # 展示策略可视化（单次运行的结果）
    env_viz = gym.make("CliffWalking-v0")
    sarsa_q, _ = sarsa(env_viz, NUM_EPISODES, MAX_STEPS,
                        LEARNING_RATE, DISCOUNT_FACTOR, EPSILON)
    env_viz.close()

    env_viz = gym.make("CliffWalking-v0")
    ql_q, _ = q_learning(env_viz, NUM_EPISODES, MAX_STEPS,
                          LEARNING_RATE, DISCOUNT_FACTOR, EPSILON)
    env_viz.close()

    visualize_policy(sarsa_q, "SARSA (保守路径)")
    visualize_policy(ql_q, "Q-Learning (激进路径)")

    # 绘制对比图
    plot_comparison(all_sarsa_rewards.tolist(), all_ql_rewards.tolist())

    print("""
=== SARSA vs Q-Learning 对比完成！===

核心发现：
  ✓ Q-Learning（off-policy）学到"沿悬崖走"的最短路径
    → 理论最优，但训练时因为探索经常掉下悬崖，奖励波动大
  ✓ SARSA（on-policy）学到"绕远路"的安全路径
    → 不是最短路径，但训练时更稳定，平均奖励更高

  这就是 On-policy vs Off-policy 的核心区别：
    SARSA 会把探索时的"失误"考虑进去，所以学到更保守的策略
    Q-Learning 假设未来总是走最优，所以学到更激进的策略

下一章 → 运行 python 04_dqn/01_cartpole_dqn.py 进入深度强化学习！
""")
