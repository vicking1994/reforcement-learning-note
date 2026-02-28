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
EPSILON_DECAY = 0.0005    # Taxi 需要更多探索，衰减更慢     # ε 的衰减速率
NUM_EPISODES = 10000      # 训练多少个回合
MAX_STEPS = 100           # 每个回合最多走多少步
EVAL_EVERY = 500         # 每隔多少回合评估一次  Taxi 需要更多评估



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


env = gym.make("Taxi-v3")
q_table, rewards_per_episode, steps_per_episode = train_q_learning_taxi(env, NUM_EPISODES, MAX_STEPS)
env.close()

### first
env_eval = gym.make("Taxi-v3", render_mode="human")
done = False
state, info = env_eval.reset()

while not done:
    action = np.argmax(q_table[state])
    print(f"当前状态: {state} | 即将执行动作: {action}")
    state, reward, terminated, truncated, info = env_eval.step(action)
    done = terminated or truncated
    print(f"获得奖励: {reward} | 下一状态: {state}")
    time.sleep(1)
env_eval.close()

### second
env_eval = gym.make("Taxi-v3", render_mode="human")
done = False
state, info = env_eval.reset()

while not done:
    action = np.argmax(q_table[state])
    print(f"当前状态: {state} | 即将执行动作: {action}")
    state, reward, terminated, truncated, info = env_eval.step(action)
    done = terminated or truncated
    print(f"获得奖励: {reward} | 下一状态: {state}")
    time.sleep(1)
env_eval.close()


### third
env_eval = gym.make("Taxi-v3", render_mode="human")
done = False
state, info = env_eval.reset()

while not done:
    action = np.argmax(q_table[state])
    print(f"当前状态: {state} | 即将执行动作: {action}")
    state, reward, terminated, truncated, info = env_eval.step(action)
    done = terminated or truncated
    print(f"获得奖励: {reward} | 下一状态: {state}")
    time.sleep(1)
env_eval.close()
