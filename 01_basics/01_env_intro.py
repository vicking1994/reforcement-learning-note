"""
=============================================================
第一章（1/2）：认识强化学习环境 — Gymnasium 入门
=============================================================

强化学习（Reinforcement Learning, RL）的核心思想：
    智能体（Agent）在环境（Environment）中采取动作（Action），
    环境返回新的状态（State/Observation）和奖励（Reward），
    智能体的目标是学会一种策略（Policy），使得累积奖励最大化。

核心循环：
    状态 s → 智能体选择动作 a → 环境返回 (新状态 s', 奖励 r, 是否结束 done)

本脚本将带你认识 Gymnasium 库的基本用法：
    - 创建环境
    - 观察状态空间和动作空间
    - 执行动作并观察结果
    - 理解一个"回合"（episode）的完整流程

使用的环境：CartPole-v1
    - 一根杆子立在小车上，目标是通过左右移动小车来保持杆子不倒
    - 状态：[小车位置, 小车速度, 杆子角度, 杆子角速度]（4个连续值）
    - 动作：0（向左推）或 1（向右推）
    - 奖励：每一步存活得 +1 分
    - 结束条件：杆子倾斜超过 12°，或小车移出边界，或坚持了 500 步
=============================================================
"""

import os
import gymnasium as gym

# =====================
# 解决 Anaconda + VMware 的 OpenGL 渲染问题
# =====================
# Anaconda 自带的 OpenGL 库可能与系统冲突，以下设置强制使用系统的软件渲染
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
os.environ["MESA_GL_VERSION_OVERRIDE"] = "3.3"

# =====================
# 1. 创建环境
# =====================
# gym.make() 用于创建环境实例
# "CartPole-v1" 是环境的名字
# render_mode="human" 会打开一个可视化窗口，看到小车和杆子的动画
# 如果渲染报错，去掉 render_mode="human" 即可用纯文本模式学习
env = gym.make("CartPole-v1", render_mode="human")

print("=" * 50)
print("环境信息")
print("=" * 50)

# =====================
# 2. 观察空间和动作空间
# =====================
# 观察空间（Observation Space）：描述了状态的结构
print(f"观察空间: {env.observation_space}")
print(f"  - 形状: {env.observation_space.shape}")
print(f"  - 最小值: {env.observation_space.low}")
print(f"  - 最大值: {env.observation_space.high}")

# 动作空间（Action Space）：描述了可以执行的动作
print(f"\n动作空间: {env.action_space}")
print(f"  - 动作数量: {env.action_space.n}")
print(f"  - 动作含义: 0=向左推, 1=向右推")

# =====================
# 3. 重置环境并查看初始状态
# =====================
# reset() 会重置环境到初始状态，返回初始观察值和额外信息
observation, info = env.reset(seed=42)  # seed 用于可复现
print(f"\n初始状态: {observation}")
print(f"  - 小车位置: {observation[0]:.4f}")
print(f"  - 小车速度: {observation[1]:.4f}")
print(f"  - 杆子角度: {observation[2]:.4f} rad")
print(f"  - 杆子角速度: {observation[3]:.4f} rad/s")

# =====================
# 4. 执行单步动作
# =====================
print("\n" + "=" * 50)
print("执行一步动作（向右推）")
print("=" * 50)

# step(action) 执行一个动作，返回5个值：
#   observation: 新状态
#   reward: 这一步获得的奖励
#   terminated: 是否因为"失败"而结束（例如杆子倒了）
#   truncated: 是否因为"截断"而结束（例如达到最大步数）
#   info: 额外调试信息
action = 1  # 向右推
observation, reward, terminated, truncated, info = env.step(action)

print(f"执行动作: {action} (向右推)")
print(f"新状态: {observation}")
print(f"奖励: {reward}")
print(f"是否终止: {terminated}")
print(f"是否截断: {truncated}")

# =====================
# 5. 运行一个完整的回合（episode）
# =====================
print("\n" + "=" * 50)
print("运行一个完整回合（随机动作）")
print("=" * 50)

observation, info = env.reset(seed=42)
total_reward = 0  # 累积奖励
step_count = 0    # 步数计数

# 当回合没有结束时，不断执行动作
done = False
while not done:
    # 随机选择一个动作（这就是"随机策略"）
    action = env.action_space.sample()

    # 执行动作
    observation, reward, terminated, truncated, info = env.step(action)

    total_reward += reward
    step_count += 1

    # 回合结束的两种情况：terminated（失败）或 truncated（截断）
    done = terminated or truncated

print(f"回合结束！")
print(f"  - 总步数: {step_count}")
print(f"  - 累积奖励: {total_reward}")
print(f"  - 结束原因: {'杆子倒了/小车出界' if terminated else '达到最大步数'}")

# =====================
# 6. 关闭环境
# =====================
env.close()

print("\n" + "=" * 50)
print("总结")
print("=" * 50)
print("""
你刚刚看到了强化学习的基本流程：
1. 创建环境 → gym.make()
2. 重置环境 → env.reset()
3. 执行动作 → env.step(action)
4. 循环直到回合结束 → terminated or truncated
5. 关闭环境 → env.close()

用随机策略，小车大约只能坚持 20-30 步。
在后面的章节中，我们将学习如何训练智能体做得更好！

下一步：运行 02_random_agent.py 看看随机策略的统计表现。
""")
