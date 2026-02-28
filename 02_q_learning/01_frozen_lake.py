"""
=============================================================
第二章（1/2）：Q-Learning 算法 — FrozenLake 环境
=============================================================

Q-Learning 是最经典的强化学习算法之一，属于"表格型"方法。

核心思想：
    维护一个 Q 表（Q-table），记录每个 (状态, 动作) 对的价值。
    通过不断与环境交互，更新 Q 表中的值，最终学到最优策略。

Q 值的含义：
    Q(s, a) = 在状态 s 下执行动作 a，然后按照最优策略行动，能获得的期望累积奖励

贝尔曼方程的思想（Bellman Equation）：
    由数学家 Richard Bellman 在 1950 年代提出的通用原理：
        "全局最优 = 当前一步的收益 + 剩余部分的最优"

    这个思想被广泛应用于最短路径、背包问题、动态规划等领域。
    Watkins 在 1989 年发明 Q-Learning 时，借用了这个思想来设计更新规则。

Q-Learning 更新规则（基于贝尔曼方程）：
    Q(s, a) ← Q(s, a) + α * [r + γ * max_a' Q(s', a') - Q(s, a)]
    ├─旧值─┤               ├─────目标值─────┤   ├─旧值─┤
                            ├──────────误差──────────────┤

    公式拆解：
        ① Q(s,a)                  旧值：之前觉得这个动作值多少分
        ② r                       即时奖励：这一步真实拿到了多少分
        ③ γ * max_a' Q(s', a')    未来价值：到了新状态后，未来最多还能拿多少
        ④ r + γ * max Q(s',a')    目标值 = 即时奖励 + 未来价值（贝尔曼思想！）
        ⑤ 目标值 - 旧值            误差：我猜错了多少
        ⑥ α * 误差                 只修正一小步（小步调整更稳定）

    其中：
        α (alpha)  = 学习率，控制每次更新的步长（0~1），像调音旋钮每次拧一点
        γ (gamma)  = 折扣因子，控制对未来奖励的重视程度（0~1），越大越重视长远
        r          = 即时奖励
        s'         = 执行动作后的新状态
        max_a' Q(s', a') = 新状态下所有动作的最大 Q 值

    直觉理解：
        每次与环境交互后，用"真实经历"来修正 Q 表中的"猜测值"，
        经过成千上万次修正，Q 表就逐渐收敛到真实值。

Epsilon-Greedy 策略：
    - 以概率 ε 随机选择动作（探索，Exploration）
    - 以概率 1-ε 选择 Q 值最大的动作（利用，Exploitation）
    - ε 逐渐减小：一开始多探索，后期多利用

FrozenLake 环境说明：
    - 4×4 的冰面网格，从左上角(S)走到右下角(G)
    - 地图：S=起点, F=冰面(安全), H=冰洞(掉进去游戏结束), G=目标
    - 动作：0=左, 1=下, 2=右, 3=上
    - 奖励：到达 G 得 +1，其他为 0
    - 注意：冰面是滑的（is_slippery=True），动作可能不会按预期执行！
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
# 超参数设置
# =====================
# 这些参数会影响学习效果，可以试着调整它们看看结果变化
LEARNING_RATE = 0.1       # α: 学习率，每次更新 Q 值的步长
DISCOUNT_FACTOR = 0.99    # γ: 折扣因子，越接近1越重视长远奖励
EPSILON_START = 1.0       # ε 的初始值（一开始完全随机探索）
EPSILON_END = 0.01        # ε 的最小值（始终保留少量探索）
EPSILON_DECAY = 0.001     # ε 的衰减速率
NUM_EPISODES = 10000      # 训练多少个回合
MAX_STEPS = 100           # 每个回合最多走多少步
EVAL_EVERY = 1000         # 每隔多少回合评估一次


def epsilon_greedy(q_table: np.ndarray, state: int, epsilon: float,
                   n_actions: int) -> int:
    """
    Epsilon-Greedy 策略：平衡探索与利用

    参数：
        q_table: Q 表
        state: 当前状态
        epsilon: 探索概率
        n_actions: 动作数量

    返回：
        选择的动作
    """
    if np.random.random() < epsilon:
        # 探索：随机选择动作
        return np.random.randint(n_actions)
    else:
        # 利用：选择 Q 值最大的动作
        return np.argmax(q_table[state])


def train_q_learning(env, num_episodes: int, max_steps: int):
    """
    Q-Learning 训练主循环

    返回：
        q_table: 训练好的 Q 表
        rewards_per_episode: 每个回合的奖励
    """
    # 获取状态和动作的数量
    n_states = env.observation_space.n    # FrozenLake: 16 个状态（4×4 网格）
    n_actions = env.action_space.n        # FrozenLake: 4 个动作（上下左右）

    # 初始化 Q 表为全零（所有状态-动作对的初始价值为 0）
    q_table = np.zeros((n_states, n_actions))

    # 记录每个回合的奖励
    rewards_per_episode = []

    # 当前的 epsilon 值
    epsilon = EPSILON_START

    print("开始训练 Q-Learning...")
    print(f"状态数: {n_states}, 动作数: {n_actions}")
    print(f"Q 表形状: {q_table.shape}")
    print()

    for episode in range(num_episodes):
        # 重置环境
        state, info = env.reset()
        total_reward = 0

        for step in range(max_steps):
            # 1. 用 ε-greedy 策略选择动作
            action = epsilon_greedy(q_table, state, epsilon, n_actions)

            # 2. 执行动作，获得反馈
            new_state, reward, terminated, truncated, info = env.step(action)

            # 3. Q-Learning 更新公式（核心！）
            # Q(s,a) ← Q(s,a) + α * [r + γ * max Q(s',a') - Q(s,a)]
            best_next_q = np.max(q_table[new_state])  # max_a' Q(s', a')
            td_target = reward + DISCOUNT_FACTOR * best_next_q * (1 - terminated)
            td_error = td_target - q_table[state, action]
            q_table[state, action] += LEARNING_RATE * td_error

            # 4. 更新状态
            state = new_state
            total_reward += reward

            if terminated or truncated:
                break

        # 记录本回合的奖励
        rewards_per_episode.append(total_reward)

        # 衰减 epsilon（逐渐减少探索，增加利用）
        epsilon = max(EPSILON_END, epsilon - EPSILON_DECAY)

        # 定期打印训练进度
        if (episode + 1) % EVAL_EVERY == 0:
            recent_rewards = rewards_per_episode[-EVAL_EVERY:]
            success_rate = sum(r > 0 for r in recent_rewards) / len(recent_rewards)
            print(f"回合 {episode + 1:5d}/{num_episodes} | "
                  f"成功率: {success_rate:.1%} | "
                  f"ε: {epsilon:.3f}")

    return q_table, rewards_per_episode


def evaluate_policy(env, q_table: np.ndarray, num_episodes: int = 100):
    """
    评估训练好的策略（不再探索，只选最优动作）
    """
    successes = 0
    for _ in range(num_episodes):
        state, _ = env.reset()
        done = False
        while not done:
            action = np.argmax(q_table[state])  # 贪心策略
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            if reward > 0:
                successes += 1
    return successes / num_episodes


def print_q_table(q_table: np.ndarray):
    """以直观的格式打印 Q 表"""
    action_names = ["←左", "↓下", "→右", "↑上"]
    print("\nQ 表（每个状态下各动作的 Q 值）：")
    print(f"{'状态':>4s} | ", end="")
    for name in action_names:
        print(f"{name:>8s}", end=" ")
    print(f"| {'最优动作':>6s}")
    print("-" * 55)

    for s in range(q_table.shape[0]):
        row, col = s // 4, s % 4
        print(f"({row},{col}) | ", end="")
        for a in range(q_table.shape[1]):
            print(f"{q_table[s, a]:8.4f}", end=" ")
        best = action_names[np.argmax(q_table[s])]
        print(f"| {best}")


def plot_training(rewards: list, window: int = 100):
    """绘制训练曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 图1：成功率曲线（滑动平均）
    success = [1 if r > 0 else 0 for r in rewards]
    if len(success) >= window:
        moving_avg = np.convolve(success, np.ones(window) / window, mode='valid')
        axes[0].plot(moving_avg, linewidth=1.5)
        axes[0].set_ylabel("Success Rate", fontsize=12)
    axes[0].set_xlabel("Episode", fontsize=12)
    axes[0].set_title(f"Q-Learning on FrozenLake (window={window})", fontsize=14)
    axes[0].set_ylim([0, 1.05])
    axes[0].grid(True, alpha=0.3)

    # 图2：Epsilon 衰减曲线
    epsilons = [max(EPSILON_END, EPSILON_START - EPSILON_DECAY * i)
                for i in range(len(rewards))]
    axes[1].plot(epsilons, linewidth=1.5, color='orange')
    axes[1].set_xlabel("Episode", fontsize=12)
    axes[1].set_ylabel("Epsilon", fontsize=12)
    axes[1].set_title("Exploration Rate Decay", fontsize=14)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frozen_lake_training.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n训练曲线已保存到 {save_path}")
    plt.show()


# =====================
# 主程序
# =====================
if __name__ == "__main__":
    print("=" * 50)
    print("Q-Learning — FrozenLake-v1")
    print("=" * 50)

    # 创建环境（is_slippery=True 表示冰面会打滑，增加难度）
    env = gym.make("FrozenLake-v1", is_slippery=True)

    # 显示地图
    print("\nFrozenLake 地图（4×4）：")
    print("S F F F    S=起点, F=冰面")
    print("F H F H    H=冰洞（危险！）")
    print("F F F H    G=目标")
    print("H F F G")
    print()

    # 训练
    q_table, rewards = train_q_learning(env, NUM_EPISODES, MAX_STEPS)

    # 打印学到的 Q 表
    print_q_table(q_table)

    # 评估最终策略
    eval_env = gym.make("FrozenLake-v1", is_slippery=True)
    success_rate = evaluate_policy(eval_env, q_table, num_episodes=1000)
    eval_env.close()

    print(f"\n最终策略评估（1000 回合）：成功率 = {success_rate:.1%}")
    print(f"（注意：由于冰面打滑，即使是最优策略也不会 100% 成功）")

    # 绘制训练曲线
    plot_training(rewards)

    env.close()

    print("""
=== Q-Learning on FrozenLake 完成！===

你学到了：
  ✓ Q 表：记录每个 (状态, 动作) 对的价值
  ✓ 贝尔曼方程：Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') - Q(s,a)]
  ✓ Epsilon-Greedy：平衡探索与利用
  ✓ 训练过程：Q 值从 0 开始逐渐收敛

下一步 → 运行 02_taxi.py 在 Taxi 环境中再练习一次 Q-Learning
""")
