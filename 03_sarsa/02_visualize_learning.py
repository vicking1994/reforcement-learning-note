"""
第三章：SARSA vs Q-Learning — 学习过程可视化

本脚本独立于 01_cliff_walking.py，专门用于：
  1. 在训练时记录指定 episode 的状态轨迹
  2. 在网格图上绘制这些轨迹（早/中/晚对比）
  3. 用图形界面（human 或 ansi）演示若干 episode

运行方式：
  cd 03_sarsa && python3 02_visualize_learning.py
"""

import os
import time
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

# 中文字体
for font_name in ["WenQuanYi Micro Hei", "Noto Sans CJK SC", "SimHei", "Microsoft YaHei"]:
    try:
        matplotlib.font_manager.findfont(font_name, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [font_name]
        break
    except ValueError:
        continue
plt.rcParams["axes.unicode_minus"] = False

# 超参数（与 01 一致）
LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.99
EPSILON = 0.1
NUM_EPISODES = 500
MAX_STEPS = 200


def sarsa_with_trajectories(env, num_episodes: int, max_steps: int, alpha: float,
                            gamma: float, epsilon: float, record_episodes=None):
    """SARSA，并记录指定 episode 的状态轨迹。"""
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    q_table = np.zeros((n_states, n_actions))
    rewards_per_episode = []
    trajectories = {}
    record_set = set(record_episodes) if record_episodes else set()

    for episode in range(num_episodes):
        state, _ = env.reset()
        if episode in record_set:
            path = [state]
        if np.random.random() < epsilon:
            action = np.random.randint(n_actions)
        else:
            action = np.argmax(q_table[state])
        total_reward = 0

        for step in range(max_steps):
            new_state, reward, terminated, truncated, _ = env.step(action)
            if episode in record_set:
                path.append(new_state)
            if np.random.random() < epsilon:
                new_action = np.random.randint(n_actions)
            else:
                new_action = np.argmax(q_table[new_state])
            td_target = reward + gamma * q_table[new_state, new_action] * (1 - terminated)
            q_table[state, action] += alpha * (td_target - q_table[state, action])
            state, action = new_state, new_action
            total_reward += reward
            if terminated or truncated:
                break

        rewards_per_episode.append(total_reward)
        if episode in record_set:
            trajectories[episode] = path

    return q_table, rewards_per_episode, trajectories


def q_learning_with_trajectories(env, num_episodes: int, max_steps: int, alpha: float,
                                  gamma: float, epsilon: float, record_episodes=None):
    """Q-Learning，并记录指定 episode 的状态轨迹。"""
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    q_table = np.zeros((n_states, n_actions))
    rewards_per_episode = []
    trajectories = {}
    record_set = set(record_episodes) if record_episodes else set()

    for episode in range(num_episodes):
        state, _ = env.reset()
        if episode in record_set:
            path = [state]
        total_reward = 0

        for step in range(max_steps):
            if np.random.random() < epsilon:
                action = np.random.randint(n_actions)
            else:
                action = np.argmax(q_table[state])
            new_state, reward, terminated, truncated, _ = env.step(action)
            if episode in record_set:
                path.append(new_state)
            best_next_q = np.max(q_table[new_state])
            td_target = reward + gamma * best_next_q * (1 - terminated)
            q_table[state, action] += alpha * (td_target - q_table[state, action])
            state = new_state
            total_reward += reward
            if terminated or truncated:
                break

        rewards_per_episode.append(total_reward)
        if episode in record_set:
            trajectories[episode] = path

    return q_table, rewards_per_episode, trajectories


def plot_trajectories_on_grid(trajectories_sarsa: dict, trajectories_ql: dict,
                              episode_indices: list, rows: int = 4, cols: int = 12):
    """在 4×12 网格上绘制 SARSA 与 Q-Learning 在指定 episode 的行走轨迹。"""
    n_ep = len(episode_indices)
    fig, axes = plt.subplots(2, n_ep, figsize=(2 * n_ep, 6))
    if n_ep == 1:
        axes = axes.reshape(2, 1)

    for i, ep in enumerate(episode_indices):
        for ax_row, traj_dict, title in [
            (axes[0], trajectories_sarsa, "SARSA"),
            (axes[1], trajectories_ql, "Q-Learning"),
        ]:
            ax = ax_row[i]
            ax.set_xlim(-0.5, cols - 0.5)
            ax.set_ylim(rows - 0.5, -0.5)
            ax.set_aspect("equal")
            ax.set_title(f"{title} — Episode {ep}")
            for r in range(rows + 1):
                ax.axhline(r - 0.5, color="gray", linewidth=0.5)
            for c in range(cols + 1):
                ax.axvline(c - 0.5, color="gray", linewidth=0.5)
            for c in range(1, cols - 1):
                ax.add_patch(plt.Rectangle((c - 0.5, 2.5), 1, 1, facecolor="lightcoral", alpha=0.5))
            ax.plot(0, 3, "gs", markersize=12)
            ax.plot(cols - 1, 3, "g^", markersize=12)
            if ep in traj_dict:
                path = traj_dict[ep]
                if len(path) >= 2:
                    xs = [s % cols for s in path]
                    ys = [s // cols for s in path]
                    ax.plot(xs, ys, "b.-", linewidth=2, markersize=6)
                    ax.plot(xs[0], ys[0], "go", markersize=8)
                    ax.plot(xs[-1], ys[-1], "r*", markersize=10)

    plt.suptitle("学习过程：不同 Episode 的行走轨迹", fontsize=14)
    plt.tight_layout()
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cliff_walking_trajectories.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\n轨迹图已保存到 {save_path}")
    plt.show()


def run_demo_with_render(q_table: np.ndarray, algorithm_name: str = "Policy",
                         num_episodes: int = 3, max_steps: int = 100, step_delay: float = 0.4):
    """用训练好的 Q 表在 CliffWalking 上运行若干 episode，图形界面实时显示。"""
    try:
        env = gym.make("CliffWalking-v1", render_mode="human")
    except Exception:
        env = gym.make("CliffWalking-v1", render_mode="ansi")
        print("(human 渲染不可用，使用 ansi 文字输出)")

    for ep in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0
        for _ in range(max_steps):
            action = np.argmax(q_table[state])
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            if getattr(env, "render_mode", None) == "ansi":
                out = env.render()
                if out is not None:
                    print(out)
            time.sleep(step_delay)
            if terminated or truncated:
                break
        print(f"  [{algorithm_name}] Episode {ep + 1}: 总奖励 {total_reward}")
    env.close()


if __name__ == "__main__":
    EPISODES_TO_RECORD = [0, 100, 200, 300, 499]
    print("=" * 60)
    print("SARSA vs Q-Learning — 学习过程可视化")
    print("=" * 60)
    print(f"训练 {NUM_EPISODES} 回合，记录 Episode {EPISODES_TO_RECORD} 的轨迹")
    print()

    env = gym.make("CliffWalking-v1")
    print("训练 SARSA...")
    sarsa_q, sarsa_rewards, sarsa_trajectories = sarsa_with_trajectories(
        env, NUM_EPISODES, MAX_STEPS,
        LEARNING_RATE, DISCOUNT_FACTOR, EPSILON,
        record_episodes=EPISODES_TO_RECORD,
    )
    env.close()

    env = gym.make("CliffWalking-v1")
    print("训练 Q-Learning...")
    ql_q, ql_rewards, ql_trajectories = q_learning_with_trajectories(
        env, NUM_EPISODES, MAX_STEPS,
        LEARNING_RATE, DISCOUNT_FACTOR, EPSILON,
        record_episodes=EPISODES_TO_RECORD,
    )
    env.close()

    print(f"\nSARSA 最后 100 回合平均奖励: {np.mean(sarsa_rewards[-100:]):.1f}")
    print(f"Q-Learning 最后 100 回合平均奖励: {np.mean(ql_rewards[-100:]):.1f}")

    # 在网格上绘制轨迹
    plot_trajectories_on_grid(sarsa_trajectories, ql_trajectories, EPISODES_TO_RECORD)

    # 图形界面演示
    print("\n" + "=" * 60)
    print("图形界面演示（每步间隔 0.4 秒）")
    print("=" * 60)
    run_demo_with_render(sarsa_q, "SARSA", num_episodes=2, step_delay=0.4)
    run_demo_with_render(ql_q, "Q-Learning", num_episodes=2, step_delay=0.4)
    print("\n演示结束。")
