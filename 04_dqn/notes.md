# 第四章学习笔记：Deep Q-Network (DQN)

本章用**神经网络**来逼近 Q 函数。下面先简要回顾神经网络入门知识，再进入 DQN。

---

## 0. 神经网络入门（与 DQN 相关的部分）

### 0.1 神经网络是什么？

神经网络是由**层**和**参数**组成的函数：输入一个向量，经过若干层计算，得到输出向量。  
在 DQN 里，输入是**状态** $s$，输出是**每个动作的 Q 值**，即用网络近似 $Q(s, a)$。

**典型结构**：输入层 → 隐藏层（可多层）→ 输出层。

```
  [状态 s]  →  输入层  →  隐藏层  →  隐藏层  →  输出层  →  [Q(s,0), Q(s,1), ...]
     ↓            ↓          ↓          ↓          ↓
   如 4 维      线性+ReLU  线性+ReLU   线性      如 2 维（CartPole）
```

![Q 网络结构示意（CartPole：4→128→128→2）](q_network_structure.png)

### 0.2 全连接层（线性层）

一层做的事就是一次**线性变换**加（可选）**激活函数**：

$$\mathbf{h} = f(\mathbf{W} \mathbf{x} + \mathbf{b})$$

- $\mathbf{x}$：输入向量（如状态 $s$，维度 $d_{\text{in}}$）。
- $\mathbf{W}$：权重矩阵，形状 $d_{\text{out}} \times d_{\text{in}}$；$\mathbf{b}$：偏置，维度 $d_{\text{out}}$。  
  这些就是**可学习参数** $\theta$ 的一部分。
- $f$：激活函数（见下）；输出层有时不用激活，直接 $\mathbf{W}\mathbf{x}+\mathbf{b}$。
**直觉**：每一层把输入做“加权求和 + 偏置”，再通过非线性 $f$，得到更抽象的特征。

### 0.3 激活函数：ReLU

**为什么要有激活函数？不用的话输入也能前向传播啊？**

能前向传播没错，但若**不用任何非线性激活**，只做“线性层叠”：

$$\mathbf{h}_1 = \mathbf{W}_1 \mathbf{s} + \mathbf{b}_1,\quad \mathbf{h}_2 = \mathbf{W}_2 \mathbf{h}_1 + \mathbf{b}_2,\quad \mathbf{q} = \mathbf{W}_3 \mathbf{h}_2 + \mathbf{b}_3$$

代入可知 $\mathbf{q} = \mathbf{W}_3(\mathbf{W}_2(\mathbf{W}_1 \mathbf{s} + \mathbf{b}_1) + \mathbf{b}_2) + \mathbf{b}_3$，展开后仍是**一个**线性函数：$\mathbf{q} = \mathbf{W}_{\text{总}} \mathbf{s} + \mathbf{b}_{\text{总}}$。  
也就是说：**再多层线性层，等价于一层线性**，只能学直线/平面，学不了曲线、复杂边界。

而 Q 函数 $Q(s,a)$ 通常是非线性的（状态和 Q 值的关系不是简单直线）。所以要加**非线性**激活 $f$，让“线性层 + $f$”变成非线性变换，多层堆叠后才能逼近复杂函数。  
**作用总结**：激活函数提供**非线性**，使多层网络≠一层线性，从而具备足够的表达能力。

---

**ReLU**（Rectified Linear Unit）是 DQN 里最常用的激活：

$$\text{ReLU}(z) = \max(0, z) = \begin{cases} z & z \geq 0 \\ 0 & z < 0 \end{cases}$$

- 计算简单，且能引入非线性，让网络能逼近复杂函数。
- 本仓库的 Q 网络在隐藏层使用 ReLU，输出层不加激活（直接输出 Q 值）。

### 0.4 前向传播（Forward）

“前向”指从输入算到输出、不更新参数的过程：

1. 输入 $s$ 进入第一层：$\mathbf{h}_1 = \text{ReLU}(\mathbf{W}_1 s + \mathbf{b}_1)$。
2. 再进下一层：$\mathbf{h}_2 = \text{ReLU}(\mathbf{W}_2 \mathbf{h}_1 + \mathbf{b}_2)$。
3. 最后一层（输出层）：$\mathbf{q} = \mathbf{W}_3 \mathbf{h}_2 + \mathbf{b}_3$，得到每个动作的 Q 值。

整体可写成 $Q(s, \cdot; \theta) = \text{Network}_\theta(s)$，其中 $\theta = \{\mathbf{W}_1, \mathbf{b}_1, \mathbf{W}_2, \mathbf{b}_2, \ldots\}$。

### 0.5 损失函数与梯度下降

训练的目标是让网络输出“接近”我们想要的值：

- 定义**损失** $\mathcal{L}(\theta)$（$\mathcal{L}$ 读作“花体 L”，表示 Loss 损失；括号里是参数 $\theta$，即预测值与目标值的均方误差）。
- 用**梯度下降**更新参数：$\theta \leftarrow \theta - \alpha \cdot \nabla_\theta \mathcal{L}(\theta)$。
- $\nabla_\theta \mathcal{L}$ 由**反向传播**（Backpropagation）自动计算：从输出层往回，用链式法则算每一层参数对 $\mathcal{L}$ 的梯度。

在 DQN 里，损失就是 TD 误差的平方（MSE），目标值由目标网络给出；训练时对 $\theta$ 做梯度下降即可。

### 0.6 和 DQN 的对应关系

| 概念       | 在 DQN 中的含义 |
|------------|------------------|
| 输入       | 状态 $s$（如 4 维） |
| 输出       | 各动作的 Q 值 $[Q(s,0), Q(s,1), \ldots]$ |
| 参数 $\theta$ | 所有层的 $\mathbf{W}$、$\mathbf{b}$ |
| 损失       | $(Q(s,a;\theta) - y)^2$，$y$ 为 TD 目标 |
| 训练       | 用经验回放采样的 batch 算 loss，对 $\theta$ 梯度下降 |

掌握以上即可理解“用神经网络近似 Q、用梯度下降更新”的 DQN 核心。更系统的神经网络/深度学习课程可参考其他资料。

---

## 1. 为什么需要 DQN？

### Q 表的局限

| 环境 | 状态空间 | Q 表是否可行 |
|------|----------|-------------|
| FrozenLake | 16 个离散状态 | 可行，$16 \times 4 = 64$ 个 Q 值 |
| Taxi | 500 个离散状态 | 可行，$500 \times 6 = 3000$ 个 Q 值 |
| **CartPole** | **连续**（4 个浮点数） | **不可行**，状态无穷多，无法建表 |
| Atari 游戏 | 像素帧，约 $10^{67}$ 量级 | 完全不可行 |

**结论**：当状态是**连续**或**高维**时，无法用表格存储 $Q(s,a)$，必须用**函数逼近**——用带参数的函数 $Q(s,a;\theta)$ 来近似真正的 $Q$。  
**DQN** = 用**神经网络**作为 $Q(s,a;\theta)$ 的近似，即 Deep Q-Network。

---

## 2. 从 Q 表到 Q 网络

### Q-Learning（表格型）

$$Q(s, a) \leftarrow Q(s, a) + \alpha \cdot \left[ r + \gamma \cdot \max_{a'} Q(s', a') - Q(s, a) \right]$$

- $s$ 是离散索引，直接查表 $Q[s][a]$。

### DQN（函数逼近）

用神经网络 $Q(s,a;\theta)$ 表示 Q 值：输入状态 $s$，输出每个动作的 Q 值向量。  
（记法上：**逗号**隔开的是自变量 $s,a$，**分号**后是**参数** $\theta$，即“Q 是 $s,a$ 的函数，由参数 $\theta$ 决定”。）

$$Q(s, \cdot; \theta) = \text{Network}_\theta(s) \in \mathbb{R}^{|\mathcal{A}|}$$

**上式含义**：
- $Q(s, \cdot; \theta)$：中间的 **$\cdot$** 表示“所有动作”，即 $Q(s, a; \theta)$ 在 $a = 0, 1, \ldots$ 时组成的**向量** $[Q(s,0), Q(s,1), \ldots]$。
- $\text{Network}_\theta(s)$：把状态 $s$ 输入到参数为 $\theta$ 的网络，得到的**输出向量**。
- 等号表示：**“所有动作的 Q 值” = 网络一次前向传播的输出**（不逐个算 $Q(s,a)$，而是一次算出整条向量）。
- $\in \mathbb{R}^{|\mathcal{A}|}$：输出是 $|\mathcal{A}|$ 维实向量（$|\mathcal{A}|$ = 动作个数，如 CartPole 为 2）。  
  **为何写成 $\mathbb{R}^{|\mathcal{A}|}$？**  
  $\mathbb{R}$ 表示实数集；$\mathbb{R}^n$ 表示“$n$ 维实向量”的集合（每个分量都是实数）。这里向量长度 = 动作个数 $|\mathcal{A}|$，所以用 $\mathbb{R}^{|\mathcal{A}|}$ 表示“一条有 $|\mathcal{A}|$ 个实数的向量”，即每个动作一个 Q 值。  
  **为什么是 $|\mathcal{A}|$ 而不是 $\mathcal{A}$？**  
  $\mathcal{A}$ 是**动作的集合**（如 $\{0,1\}$）；两条竖线 $|\mathcal{A}|$ 表示集合的**基数**（元素个数），是一个**数**（如 2）。我们写 $\mathbb{R}^n$ 时指数必须是**数**（维数），所以要用 $|\mathcal{A}|$，不能直接用集合 $\mathcal{A}$。

- 参数 $\theta$：网络权重。
- 输入：状态 $s$（如 CartPole 的 4 维向量）。
- 输出：每个动作一个标量，如 $[Q(s,0), Q(s,1)]$。

**更新目标**：让 $Q(s,a;\theta)$ 逼近 TD 目标 $r + \gamma \cdot \max_{a'} Q(s',a';\theta^-)$，其中 $\theta^-$ 是**目标网络**的参数（见下）。

---

## 3. DQN 更新公式与 Loss

### TD 目标（用目标网络）

$$y = r + \gamma \cdot \max_{a'} Q(s', a'; \theta^-) \cdot (1 - \text{done})$$

- $\theta$：**在线网络**参数（当前在更新的网络）。
- $\theta^-$：**目标网络**参数（定期从 $\theta$ 复制，平时固定）。
- $\text{done}$：是否终止，终止时未来价值为 0。

### Loss（均方误差）

$$\mathcal{L}(\theta) = \mathbb{E}_{(s,a,r,s',\text{done}) \sim \mathcal{D}} \left[ \left( Q(s, a; \theta) - y \right)^2 \right]$$

**公式逐项解释**：

| 部分 | 含义 |
|------|------|
| $\mathcal{L}(\theta)$ | 损失函数：依赖网络参数 $\theta$，越小说明预测越准。 |
| $\mathbb{E}_{\cdots \sim \mathcal{D}}$ | **$\mathbb{E}$** 读作“期望”（Expectation）。对从 $\mathcal{D}$ 里**随机采样**出来的转移求**期望**。实际训练时用一批样本的**平均**来近似这个期望。**为何写 $\mathbb{E}$ 不用 $E$？** 花体 $\mathbb{E}$（黑板粗体）是数学里表示“期望算子”的惯用记号，和普通变量 $E$ 区分开。 |
| $(s,a,r,s',\text{done}) \sim \mathcal{D}$ | 一条经验：当前状态、动作、奖励、下一状态、是否结束；从经验回放缓冲区 $\mathcal{D}$ 里抽出来。 |
| $Q(s, a; \theta)$ | **当前网络**在状态 $s$ 下对动作 $a$ 的 Q 值预测。 |
| $y$ | **目标值**（TD 目标），即 $y = r + \gamma \cdot \max_{a'} Q(s', a'; \theta^-) \cdot (1-\text{done})$，用目标网络算的“应该接近多少”。 |
| $(Q - y)^2$ | 预测与目标的**平方误差**（一条样本上的损失）。 |
| $\mathbb{E}[\cdots]$ | 对所有可能采到的转移，取这个平方误差的**平均**，就得到 $\mathcal{L}(\theta)$。 |

**直觉**：让网络预测的 $Q(s,a;\theta)$ 尽量接近目标 $y$；损失 = 预测与目标差的平方在经验分布上的平均，用梯度下降减小这个损失就是在“拉近”预测和目标。

即：在从经验回放 $\mathcal{D}$ 中采样的批次上，对 TD 误差做 MSE，再对 $\theta$ 做梯度下降。

### 梯度更新

$$\theta \leftarrow \theta - \alpha \cdot \nabla_\theta \mathcal{L}(\theta)$$

---

## 4. 经验回放（Experience Replay）

### 做法

- 每步把一条**转移** $(s, a, r, s', \text{done})$ 存入**固定容量**的缓冲区 $\mathcal{D}$（如 10000 条）。
- 训练时从 $\mathcal{D}$ 中**随机采样**一个 batch（如 64 条），用这批数据算 loss 并更新 $\theta$。

### 为什么要随机采样？

| 按顺序用最近的数据 | 随机采样 |
|--------------------|----------|
| 相邻样本高度相关（$s$ 与 $s'$ 很接近） | 打乱时间顺序，相关性减弱 |
| 容易过拟合到“最近这一段”轨迹 | 更像在多样本上做监督学习 |
| 训练不稳定 | 更稳定，收敛更好 |

**直觉**：像把“玩游戏得到的经验”先存起来，再像训练监督学习那样**随机抽一批**来学，而不是盯着刚发生的一步学。

---

## 5. 目标网络（Target Network）

### 问题：若用同一网络既算当前 Q 又算目标 $y$

$$y = r + \gamma \cdot \max_{a'} Q(s', a'; \theta)$$

- 每次更新 $\theta$ 后，$Q(s',\cdot;\theta)$ 也跟着变。
- 目标 $y$ 依赖正在被更新的网络 → “目标在动”，训练容易发散或不稳定。

### 做法：双网络

- **在线网络** $Q(s,a;\theta)$：用来选动作、算当前 Q、参与梯度更新。
- **目标网络** $Q(s,a;\theta^-)$：只用来算 TD 目标里的 $\max_{a'} Q(s',a';\theta^-)$。
- 每隔 $C$ 步（如 10 个 episode 或每 $N$ 步）把 $\theta$ 复制给 $\theta^-$：
  $$\theta^- \leftarrow \theta$$

这样在一段时间内目标 $y$ 是固定的，训练更稳定。

---

## 6. 训练流程概览

```
1. 用 ε-greedy 选动作：以 ε 随机，以 1-ε 选 argmax_a Q(s,a;θ)
2. 执行 a，得到 r, s', done，把 (s,a,r,s',done) 存入 ReplayBuffer
3. 若 buffer 中样本数 ≥ batch_size：
   a. 随机采样一个 batch
   b. 计算 y = r + γ·max Q(s',a';θ⁻)·(1-done)
   c. Loss = MSE(Q(s,a;θ), y)
   d. 对 θ 做一步梯度下降
4. 每 C 步：θ⁻ ← θ（更新目标网络）
5. 衰减 ε
6. 重复 1–5 直到收敛
```

### 6.1 以 CartPole 为例：训练流程详解

下面用本仓库的 **CartPole-v1** 和默认超参数，把“用到了哪些网络、经验回放长什么样、每一步在干什么”说清楚。

![DQN 整体架构：环境、在线/目标网络、经验回放与数据流](dqn_architecture.png)

---

**环境与维度**

- **CartPole-v1**：状态 $s$ 为 4 维向量（小车位置、小车速度、杆角度、杆角速度），动作为 2 个（0=左推，1=右推），每步奖励 +1，回合最多 500 步。
- 代码里：`state_dim=4`，`action_dim=2`。

---

**用到了哪些网络？**

一共 **两个结构相同的 Q 网络**，都是“输入 4 维 → 隐藏 128 → 隐藏 128 → 输出 2 维”的全连接网络：

| 网络 | 变量名（代码） | 作用 |
|------|----------------|------|
| **在线网络** | `q_network` | ① 选动作：输入当前 $s$，输出 $[Q(s,0), Q(s,1)]$，选 argmax（或 ε 时随机）；② 算当前 Q：训练时算 $Q(s,a;\theta)$；③ 被梯度更新。 |
| **目标网络** | `target_network` | 只用来算 TD 目标里的 $\max_{a'} Q(s',a';\theta^-)$，**不**用来选动作，**不**被梯度更新；参数每隔 10 个回合从在线网络复制一次。 |

初始化时：两个网络结构、参数完全一致；之后只有在线网络每步更新，目标网络定期被“整盘复制”为在线网络的当前参数。

---

**经验回放长什么样？**

- **数据结构**：一个固定最大长度的队列（代码里 `deque(maxlen=10000)`），即 **ReplayBuffer**，最多存 10000 条经验；满了以后新进来一条，最旧的一条被挤掉。
- **一条经验**：一个元组  
  `(state, action, reward, next_state, done)`  
  例如：
  - `state`：当前状态，numpy 数组 shape=(4,)，如 `[0.02, -0.01, 0.03, 0.01]`
  - `action`：执行的动作，0 或 1
  - `reward`：本步奖励，CartPole 里每步是 1.0（或 0，若用 gym 的 done 时给 0）
  - `next_state`：下一状态，shape=(4,)
  - `done`：是否回合结束，0.0 或 1.0（浮点是为了后面算 target 时做乘法）

**示意**（缓冲区里有很多条，这里只写 3 条）：

```
buffer[0] = ( array([0.02,-0.01, 0.03, 0.01]), 1, 1.0, array([0.02,-0.02, 0.04, 0.02]), 0.0 )
buffer[1] = ( array([...]), 0, 1.0, array([...]), 0.0 )
...
buffer[9999] = ( ... )
```

训练时**不会**按顺序取，而是 **random.sample(buffer, 64)**，随机抽 64 条出来作为一个 batch。

---

**训练步骤（和代码一一对应）**

![训练单步流程：选动作 → 执行 → 存 buffer → 采样 → 算 loss → 更新](dqn_training_flow.png)

**初始化（只做一次）**

- 创建环境 `CartPole-v1`，得到 `state_dim=4`，`action_dim=2`。
- 创建 **DQNAgent**：
  - 两个 Q 网络：`q_network`（在线）、`target_network`（目标），结构都是 4→128→128→2。
  - 经验回放：`ReplayBuffer(capacity=10000)`。
  - 超参数：如 `gamma=0.99`，`batch_size=64`，`target_update_freq=10`，`epsilon=1.0` 等。

**每个回合（episode）**

1. `env.reset()` 得到初始状态 `state`，例如 `shape=(4,)`。
2. **本回合内循环**（最多 500 步，或直到 `done`）：
   - **选动作**：`action = agent.select_action(state)`  
     - 以概率 `epsilon` 随机 0 或 1；否则把 `state` 送进 **在线网络**，取输出两个 Q 值中 argmax 对应的动作。
   - **与环境交互**：`next_state, reward, terminated, truncated, _ = env.step(action)`，`done = terminated or truncated`。
   - **存经验**：`agent.store_experience(state, action, reward, next_state, float(done))`  
     → 即 `replay_buffer.push(...)`，把这一条 `(s,a,r,s',done)` 放进队列。
   - **训练一步**：`loss = agent.train_step()`  
     - 若 `len(replay_buffer) < 64`：不更新，返回 `None`。  
     - 否则：从 buffer **随机采样 64 条**，得到 4 个张量：`states` (64,4)，`actions` (64,)，`rewards` (64,)，`next_states` (64,4)，`dones` (64,)。  
     - **当前 Q**：用 **在线网络** 对 `states` 前向，得到 (64,2)，再用 `gather` 按 `actions` 取出每条样本对应的 $Q(s,a)$，得到 (64,) 的 `current_q`。  
     - **目标 Q**：用 **目标网络** 对 `next_states` 前向，得到 (64,2)，取每行 max 得到 (64,) 的 `next_q`；然后  
       `target_q = rewards + gamma * next_q * (1 - dones)`  
       即 $y = r + \gamma \cdot \max_{a'} Q(s',a';\theta^-) \cdot (1-\text{done})$。  
     - **Loss**：`loss = MSELoss(current_q, target_q)`，对在线网络做 `loss.backward()` 和 `optimizer.step()`。  
     - 返回这一轮的 `loss.item()` 用于记录。
   - `state = next_state`，`total_reward += reward`；若 `done` 则跳出本回合循环。
3. **回合结束**：`agent.end_episode()`  
   - `epsilon *= 0.995`（并 clamp 到不小于 0.01）。  
   - `episode_count += 1`；若 `episode_count % 10 == 0`，则 **把在线网络参数完整复制到目标网络**（`target_network.load_state_dict(q_network.state_dict())`）。

**重复很多个回合**（如 500），直到最近若干回合平均奖励达到设定阈值或跑完。

---

**小结（CartPole 对应关系）**

| 概念 | CartPole 里具体是什么 |
|------|------------------------|
| 状态 $s$ | 长度 4 的向量（位置、速度、角度、角速度） |
| 动作 | 0 或 1（左推/右推） |
| 在线网络 | 4→128→128→2，选动作 + 算 current_q + 被更新 |
| 目标网络 | 同上结构，只算 next_q 用于 target_q，每 10 回合复制在线网络 |
| 经验回放 | 最多 10000 条 (s,a,r,s',done)，训练时随机抽 64 条 |
| 一步训练 | 采样 64 条 → current_q（在线）→ target_q（目标）→ MSE → 只更新在线网络 |

---

## 7. 关键超参数

| 符号/名称 | 典型值 | 含义 |
|-----------|--------|------|
| $\alpha$ (lr) | $10^{-3}$ | 学习率 |
| $\gamma$ | 0.99 | 折扣因子 |
| $\epsilon$ start/end | 1.0 → 0.01 | 探索率及其衰减 |
| buffer_size | 10000 | 经验回放容量 |
| batch_size | 64 | 每次更新用的样本数 |
| target_update_freq | 10 | 每多少个 episode 更新一次目标网络 |
| hidden_dim | 128 | Q 网络隐藏层大小 |

---

## 8. Q-Learning（表格） vs DQN（网络）

| 项目 | Q-Learning | DQN |
|------|------------|-----|
| $Q$ 的表示 | 表格 $Q[s][a]$ | 网络 $Q(s,a;\theta)$ |
| 状态空间 | 离散、有限 | 连续/高维均可 |
| 更新方式 | 直接改表项 | 梯度下降最小化 TD 误差 |
| 数据使用 | 当前转移即可更新 | 需经验回放 + 批量采样 |
| 稳定性 | 表格收敛性有保证 | 需目标网络 + 回放才稳定 |

---

## 9. 公式速查

**TD 目标（目标网络）：**

$$y = r + \gamma \cdot \max_{a'} Q(s', a'; \theta^-) \cdot (1 - \text{done})$$

**Loss（MSE）：**

$$\mathcal{L} = \frac{1}{|\mathcal{B}|} \sum_{(s,a,r,s',\text{done}) \in \mathcal{B}} \left( Q(s, a; \theta) - y \right)^2$$

**目标网络更新（每 $C$ 步）：**

$$\theta^- \leftarrow \theta$$

---

## 10. 延伸：Double DQN、Dueling、Prioritized Replay

- **Double DQN**：用在线网络选 $a' = \arg\max_{a'} Q(s',a';\theta)$，用目标网络只算 $Q(s',a';\theta^-)$，减轻 Q 值过估计。
- **Dueling DQN**：把 Q 拆成 $V(s)$ + 优势 $A(s,a)$，有时学得更稳。
- **Prioritized Replay**：按 TD 误差大小给样本赋权，优先重放“误差大”的转移，加速学习。

本章实现的是**原始 DQN**（经验回放 + 目标网络），掌握后可以再尝试上述变体。
