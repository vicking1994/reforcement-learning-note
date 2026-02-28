import os
import time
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
        state, info = env.reset(seed=int(42+epsilon*100))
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


def generate_action(q_table: np.ndarray, state: int) -> int:
    """
    根据 Q 表生成动作
    """
    return np.argmax(q_table[state])


def print_q_table(q_table: np.ndarray):
    """以直观的格式打印 Q 表"""
    action_names = ["←左", "↓下", "→右", "↑上"]
    print("\nQ 表（每个状态下各动作的 Q 值）：")
    print(f"{'状态':>4s} | ", end="")
    for name in action_names:
        print(f"{name:>8s}", end=" ")
    print(f"| {'最优动作':>6s}")
    print("-" * 55)
    for i in range(q_table.shape[0]):
        print(f"({i//4}, {i%4}) | ", end="")
        for j in range(q_table.shape[1]):
            print(f"{q_table[i, j]:>8.3f}", end=" ")
        print(f"| {action_names[np.argmax(q_table[i])]:>6s}")
    print()


def run_policy_with_render(env_name: str, q_table: np.ndarray, num_episodes: int = 3,
                           max_steps: int = 100, step_delay: float = 8,
                           is_slippery: bool = False):
    """
    用训练好的 Q 表执行策略，并可视化（弹窗或终端动画）。

    参数：
        env_name: 环境名称，如 "FrozenLake-v1"
        q_table: 训练好的 Q 表
        num_episodes: 演示几个回合
        max_steps: 每回合最大步数
        step_delay: 每步间隔秒数，便于观察
        is_slippery: 是否开启冰面打滑（与训练时一致）
    """
    # 创建带渲染的环境（human=弹窗，ansi=终端文字）
    try:
        env = gym.make(env_name, is_slippery=is_slippery, render_mode="human")
    except Exception:
        env = gym.make(env_name, is_slippery=is_slippery, render_mode="ansi")

    action_names = ["←左", "↓下", "→右", "↑上"]

    for episode in range(num_episodes):
        state, info = env.reset()
        total_reward = 0
        step_count = 0
        print(f"\n--- 演示回合 {episode + 1}/{num_episodes} ---")

        for step in range(max_steps):
            print_q_table(q_table)
            

            # 用 Q 表选最优动作（不探索）
            action = np.argmax(q_table[state])
            print(f"当前状态: ({state//4}, {state%4}) | 即将执行动作: {action_names[action]}")
            time.sleep(step_delay)
            
            state, reward, terminated, truncated, info = env.step(action)
            print(f"获得奖励: {reward} | 下一状态: ({state//4}, {state%4})")
            time.sleep(step_delay)
        
            total_reward += reward
            step_count += 1

            print(f"")

            if env.render_mode == "ansi":
                # 打印当前地图（S/F/H/G 网格）
                out = env.render()
                if out is not None:
                    print(out)
                print(f"  步数 {step_count}: 动作 {action_names[action]} -> 状态 {state}, 奖励 {reward}")


            if terminated or truncated:
                break

        result = "到达目标!" if reward > 0 else "掉洞或未完成"
        print(f"  结束: {result}, 总步数 {step_count}, 总奖励 {total_reward}")

    env.close()
    print("\n演示结束。")


env = gym.make('FrozenLake-v1', is_slippery=True)
q_table, rewards_per_episode = train_q_learning(env, NUM_EPISODES, MAX_STEPS)

print("训练完成！")
print(f"最终成功率: {sum(r > 0 for r in rewards_per_episode) / len(rewards_per_episode):.1%}")

print("\nQ 表（每个状态下各动作的 Q 值）：")
print_q_table(q_table)

# 用训练好的 Q 表执行策略并可视化
print("\n" + "=" * 50)
print("用训练好的 Q 表演示（贪心策略，无探索）")
print("=" * 50)
run_policy_with_render(
    "FrozenLake-v1",
    q_table,
    num_episodes=3,
    max_steps=100,
    is_slippery=True,  # 与上面 gym.make 一致
)

print_q_table(q_table)

