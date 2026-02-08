"""
=============================================================
第四章（辅助模块）：DQN 智能体封装
=============================================================

本文件封装了 DQN 的核心组件：
    1. QNetwork — 用神经网络替代 Q 表
    2. ReplayBuffer — 经验回放缓冲区
    3. DQNAgent — 整合训练逻辑的智能体类

为什么需要 DQN？
    - Q 表只适用于离散且较小的状态空间（如 FrozenLake 的 16 个状态）
    - 当状态是连续的（如 CartPole 的 4 个浮点数），无法用表格存储
    - 解决方案：用神经网络来逼近 Q 函数 → Deep Q-Network (DQN)

DQN 的两个关键技巧：
    1. 经验回放（Experience Replay）：
       - 将 (s, a, r, s', done) 存入缓冲区
       - 训练时随机采样一批经验来更新网络
       - 打破数据之间的时间关联性，提高训练稳定性

    2. 目标网络（Target Network）：
       - 维护两个结构相同的网络：在线网络（Q）和目标网络（Q_target）
       - Q_target 定期从 Q 复制参数，但在此之间保持不变
       - 避免"自己追自己"导致的训练不稳定

DQN 更新公式：
    loss = (Q(s,a) - [r + γ * max_a' Q_target(s', a')])²
              ↑                    ↑
          在线网络预测          目标网络计算目标值
=============================================================
"""

import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class QNetwork(nn.Module):
    """
    Q 网络：输入状态，输出每个动作的 Q 值

    用一个简单的全连接网络来逼近 Q(s, a)
    输入：状态向量（如 CartPole 的 4 维向量）
    输出：每个动作对应的 Q 值（如 CartPole 的 2 个值）
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        # 三层全连接网络
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),   # 输入层 → 隐藏层1
            nn.ReLU(),                           # 激活函数
            nn.Linear(hidden_dim, hidden_dim),   # 隐藏层1 → 隐藏层2
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),   # 隐藏层2 → 输出层（Q值）
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播：输入状态，输出 Q 值"""
        return self.network(x)


class ReplayBuffer:
    """
    经验回放缓冲区

    存储智能体与环境交互的经验 (s, a, r, s', done)
    训练时随机采样一个批次来更新网络

    为什么要随机采样？
    - 相邻时间步的经验高度相关（状态变化很小）
    - 如果按顺序训练，网络会过拟合到最近的经验
    - 随机采样打破了时间关联性，就像打乱数据集一样
    """

    def __init__(self, capacity: int = 10000):
        # 用 deque 自动淘汰最旧的经验
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """存入一条经验"""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        """随机采样一批经验"""
        batch = random.sample(self.buffer, batch_size)

        # 把一批经验拆分成各个分量
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.FloatTensor(np.array(states)),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(np.array(next_states)),
            torch.FloatTensor(dones),
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """
    DQN 智能体

    整合了 Q 网络、经验回放和训练逻辑
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128,
                 lr: float = 1e-3, gamma: float = 0.99, epsilon_start: float = 1.0,
                 epsilon_end: float = 0.01, epsilon_decay: float = 0.995,
                 buffer_size: int = 10000, batch_size: int = 64,
                 target_update_freq: int = 10):
        """
        参数：
            state_dim: 状态维度
            action_dim: 动作数量
            hidden_dim: 隐藏层大小
            lr: 学习率
            gamma: 折扣因子
            epsilon_start/end/decay: ε-greedy 参数
            buffer_size: 经验回放缓冲区大小
            batch_size: 训练批次大小
            target_update_freq: 每隔多少回合更新目标网络
        """
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        # 设备选择（有 GPU 就用 GPU）
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 在线网络（用于选择动作和计算当前 Q 值）
        self.q_network = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)

        # 目标网络（用于计算目标 Q 值，参数定期从在线网络复制）
        self.target_network = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()  # 目标网络不需要梯度

        # 优化器
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)

        # 经验回放
        self.replay_buffer = ReplayBuffer(buffer_size)

        # 训练计数
        self.episode_count = 0

    def select_action(self, state: np.ndarray) -> int:
        """
        ε-greedy 策略选择动作

        参数：
            state: 当前状态
        返回：
            选择的动作（整数）
        """
        if random.random() < self.epsilon:
            # 探索：随机动作
            return random.randint(0, self.action_dim - 1)
        else:
            # 利用：选 Q 值最大的动作
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.q_network(state_tensor)
                return q_values.argmax(dim=1).item()

    def store_experience(self, state, action, reward, next_state, done):
        """存储一条经验到回放缓冲区"""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train_step(self):
        """
        从经验回放中采样一批数据，执行一次梯度更新

        返回当前的 loss 值
        """
        # 缓冲区数据不够时不训练
        if len(self.replay_buffer) < self.batch_size:
            return None

        # 1. 从缓冲区随机采样
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # 2. 计算当前 Q 值：Q(s, a)
        # q_network 输出所有动作的 Q 值，用 gather 取出实际执行的动作对应的 Q 值
        current_q = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # 3. 计算目标 Q 值：r + γ * max_a' Q_target(s', a')
        with torch.no_grad():
            next_q = self.target_network(next_states).max(dim=1)[0]
            target_q = rewards + self.gamma * next_q * (1 - dones)

        # 4. 计算 loss（均方误差）
        loss = nn.MSELoss()(current_q, target_q)

        # 5. 梯度更新
        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()

        return loss.item()

    def update_target_network(self):
        """将在线网络的参数复制到目标网络"""
        self.target_network.load_state_dict(self.q_network.state_dict())

    def decay_epsilon(self):
        """衰减 epsilon"""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def end_episode(self):
        """回合结束时的处理"""
        self.episode_count += 1
        self.decay_epsilon()

        # 定期更新目标网络
        if self.episode_count % self.target_update_freq == 0:
            self.update_target_network()
