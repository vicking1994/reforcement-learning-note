"""
=============================================================
第四章（演示脚本）：加载训练好的 DQN 模型并图形化演示
=============================================================

使用前请先运行 01_cartpole_dqn.py 完成训练并生成模型文件 cartpole_dqn.pth。
本脚本会加载该模型，在 CartPole 环境中以图形窗口展示智能体控制杆子的过程。
"""

import os
import sys
import gymnasium as gym
import torch

# 确保能导入同目录下的 dqn_agent
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from dqn_agent import DQNAgent

# 模型文件路径（与 01_cartpole_dqn.py 中保存路径一致）
MODEL_PATH = os.path.join(SCRIPT_DIR, "cartpole_dqn.pth")


def load_agent(model_path: str = None):
    """从文件加载 DQN 模型并返回用于推理的智能体（epsilon=0）"""
    path = model_path or MODEL_PATH
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"未找到模型文件: {path}\n请先运行 01_cartpole_dqn.py 完成训练并保存模型。"
        )

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state_dim = checkpoint["state_dim"]
    action_dim = checkpoint["action_dim"]
    hidden_dim = checkpoint["hidden_dim"]

    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        epsilon_start=0,
        epsilon_end=0,
        epsilon_decay=1.0,
    )
    agent.q_network.load_state_dict(checkpoint["q_network_state_dict"])
    agent.epsilon = 0  # 演示时不探索，纯利用
    return agent


def run_demo(num_episodes: int = 5, model_path: str = None):
    """
    在图形窗口中运行 CartPole 演示。

    参数:
        num_episodes: 演示回合数（每回合直到杆子倒下或达到 500 步）
        model_path: 模型文件路径，默认使用 04_dqn/cartpole_dqn.pth
    """
    agent = load_agent(model_path)
    env = gym.make("CartPole-v1", render_mode="human")

    print("=" * 60)
    print("DQN CartPole 图形演示（无探索，仅利用）")
    print("=" * 60)
    print(f"将运行 {num_episodes} 个回合，关闭图形窗口可提前结束。\n")

    for episode in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0
        steps = 0

        while True:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            steps += 1
            state = next_state

            if terminated or truncated:
                break

        print(f"回合 {episode + 1}/{num_episodes}  奖励: {total_reward}  步数: {steps}")

    env.close()
    print("\n演示结束。")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="加载 DQN 模型并图形化演示 CartPole")
    parser.add_argument(
        "-n", "--num-episodes",
        type=int,
        default=5,
        help="演示回合数（默认 5）",
    )
    parser.add_argument(
        "-m", "--model",
        type=str,
        default=None,
        help="模型文件路径（默认 04_dqn/cartpole_dqn.pth）",
    )
    args = parser.parse_args()

    run_demo(num_episodes=args.num_episodes, model_path=args.model)
