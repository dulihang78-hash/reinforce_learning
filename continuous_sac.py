import gym
import torch
import random
import torch.nn.functional as F
from collections import deque
import numpy as np
import matplotlib.pyplot as plt

# 定义环境
class MyWrapper(gym.Wrapper):
    def __init__(self):
        env = gym.make('Pendulum-v1', render_mode='rgb_array')
        super().__init__(env)
        self.env = env
        self.step_n = 0

    def reset(self):
        state, _ = self.env.reset()
        self.step_n = 0
        return state

    def step(self, action):
        state, reward, terminated, truncated, info = self.env.step([action * 2])
        over = terminated or truncated

        # 偏移reward,便于训练
        reward = (reward + 8) / 8

        # 限制最大步数
        self.step_n += 1
        if self.step_n >= 200:
            over = True

        return state, reward, over

    # 打印游戏图像
    def show(self):
        from matplotlib import pyplot as plt
        plt.figure(figsize=(3, 3))
        plt.imshow(self.env.render())
        plt.show()

# 定义动作网络
class ModelAction(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.s = torch.nn.Sequential(
            torch.nn.Linear(3, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 64),
            torch.nn.ReLU(),
        )
        self.mu = torch.nn.Sequential(
            torch.nn.Linear(64, 1),
            torch.nn.Tanh(),
        )
        self.sigma = torch.nn.Sequential(
            torch.nn.Linear(64, 1),
            torch.nn.Tanh(),
        )

    def forward(self, state):
        state = self.s(state)
        return self.mu(state), self.sigma(state).exp()

model_action = ModelAction()

# 定义价值网络
model_value1 = torch.nn.Sequential(
    torch.nn.Linear(4, 64),
    torch.nn.ReLU(),
    torch.nn.Linear(64, 64),
    torch.nn.ReLU(),
    torch.nn.Linear(64, 1),
)

model_value2 = torch.nn.Sequential(
    torch.nn.Linear(4, 64),
    torch.nn.ReLU(),
    torch.nn.Linear(64, 64),
    torch.nn.ReLU(),
    torch.nn.Linear(64, 1),
)

model_value1_next = torch.nn.Sequential(
    torch.nn.Linear(4, 64),
    torch.nn.ReLU(),
    torch.nn.Linear(64, 64),
    torch.nn.ReLU(),
    torch.nn.Linear(64, 1),
)

model_value2_next = torch.nn.Sequential(
    torch.nn.Linear(4, 64),
    torch.nn.ReLU(),
    torch.nn.Linear(64, 64),
    torch.nn.ReLU(),
    torch.nn.Linear(64, 1),
)

model_value1_next.load_state_dict(model_value1.state_dict())
model_value2_next.load_state_dict(model_value2.state_dict())

# 玩一局游戏并记录数据
def play(env, model_action, show=False):
    data = []
    reward_sum = 0

    state = env.reset()
    over = False
    while not over:
        # 根据概率采样
        mu, sigma = model_action(torch.FloatTensor(state).reshape(1, 3))
        action = random.normalvariate(mu=mu.item(), sigma=sigma.item())

        next_state, reward, over = env.step(action)

        data.append((state, action, reward, next_state, over))
        reward_sum += reward

        state = next_state

        if show:
            import time
            env.show()
            time.sleep(0.1)

    return data, reward_sum

# 数据池
class Pool:
    def __init__(self):
        self.pool = []

    def __len__(self):
        return len(self.pool)

    def __getitem__(self, i):
        return self.pool[i]

    # 更新动作池
    def update(self, env, model_action):
        # 每次更新不少于N条新数据
        old_len = len(self.pool)
        while len(self.pool) - old_len < 200:
            self.pool.extend(play(env, model_action)[0])

        # 只保留最新的N条数据
        self.pool = self.pool[-20000:]

    # 获取一批数据样本
    def sample(self):
        data = random.sample(self.pool, 64)

        state = torch.FloatTensor(np.array([i[0] for i in data])).reshape(-1, 3)
        action = torch.FloatTensor([i[1] for i in data]).reshape(-1, 1)
        reward = torch.FloatTensor([i[2] for i in data]).reshape(-1, 1)
        next_state = torch.FloatTensor(np.array([i[3] for i in data])).reshape(-1, 3)
        over = torch.LongTensor([i[4] for i in data]).reshape(-1, 1)

        return state, action, reward, next_state, over

# 优化器
optimizer_action = torch.optim.Adam(model_action.parameters(), lr=5e-4)
optimizer_value1 = torch.optim.Adam(model_value1.parameters(), lr=5e-3)
optimizer_value2 = torch.optim.Adam(model_value2.parameters(), lr=5e-3)

def soft_update(_from, _to):
    for _from_param, _to_param in zip(_from.parameters(), _to.parameters()):
        value = _to_param.data * 0.995 + _from_param.data * 0.005
        _to_param.data.copy_(value)

def get_action_entropy(state):
    mu, sigma = model_action(torch.FloatTensor(state).reshape(-1, 3))
    dist = torch.distributions.Normal(mu, sigma)

    action = dist.rsample()

    # 求分布的熵
    entropy = dist.entropy()

    return action, entropy

def requires_grad(model, value):
    for param in model.parameters():
        param.requires_grad_(value)

alpha = 1.0

def train_value(state, action, reward, next_state, over):
    requires_grad(model_value1, True)
    requires_grad(model_value2, True)
    requires_grad(model_action, False)

    # 计算target
    with torch.no_grad():
        # 计算动作和熵
        next_action, entropy = get_action_entropy(next_state)

        # 评估next_state的价值
        input = torch.cat([next_state, next_action], dim=1)
        target1 = model_value1_next(input)
        target2 = model_value2_next(input)
        target = torch.min(target1, target2)

        # 加权熵,熵越大越好
        target = target + alpha * entropy
        target = target * 0.98 * (1 - over) + reward

    # 计算value
    input = torch.cat([state, action], dim=1)
    value = model_value1(input)
    loss = F.mse_loss(value, target)
    loss.backward()
    optimizer_value1.step()
    optimizer_value1.zero_grad()

    value = model_value2(input)
    loss = F.mse_loss(value, target)
    loss.backward()
    optimizer_value2.step()
    optimizer_value2.zero_grad()

    return loss.item()

def train_action(state):
    requires_grad(model_value1, False)
    requires_grad(model_value2, False)
    requires_grad(model_action, True)

    # 计算动作和熵
    action, entropy = get_action_entropy(state)

    # 计算value
    input = torch.cat([state, action], dim=1)
    value1 = model_value1(input)
    value2 = model_value2(input)
    value = torch.min(value1, value2)

    # 加权熵
    loss = -(value + alpha * entropy).mean()

    loss.backward()
    optimizer_action.step()
    optimizer_action.zero_grad()

    return loss.item()

def train(env, model_action):
    global alpha
    model_action.train()
    model_value1.train()
    model_value2.train()

    pool = Pool()
    
    # 添加用于记录训练过程的列表
    rewards = []
    epochs = []

    # 训练N次
    for epoch in range(100):
        # 更新N条数据
        pool.update(env, model_action)

        # 每次更新过数据后,学习N次
        for i in range(1000):
            # 采样一批数据
            state, action, reward, next_state, over = pool.sample()

            # 训练
            train_value(state, action, reward, next_state, over)
            train_action(state)

        # 更新目标网络
        soft_update(model_value1, model_value1_next)
        soft_update(model_value2, model_value2_next)

        # 降低alpha
        alpha *= 0.995

        # 测试效果
        if epoch % 10 == 0:
            test_data, test_reward = play(env, model_action)
            print(f"{epoch} {len(test_data)} {alpha:.2f} {test_reward:.1f}")
            
            # 记录奖励值用于绘图
            epochs.append(epoch)
            rewards.append(test_reward)

    # 保存模型
    torch.save(model_action.state_dict(), 'continuous_sac_action.pth')
    torch.save(model_value1.state_dict(), 'continuous_sac_value1.pth')
    torch.save(model_value2.state_dict(), 'continuous_sac_value2.pth')
    
    # 绘制训练曲线
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, rewards, marker='o')
    plt.title('Continuous SAC Training Progress')
    plt.xlabel('Epoch')
    plt.ylabel('Reward')
    plt.grid(True)
    plt.savefig('continuous_sac_training_curve.png')
    plt.show()

if __name__ == '__main__':
    env = MyWrapper()
    train(env, model_action)