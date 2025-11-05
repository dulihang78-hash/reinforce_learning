import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import gym
from collections import deque
import random

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 策略网络（Actor）
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256, log_std_min=-20, log_std_max=2):
        super(Actor, self).__init__()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean_linear = nn.Linear(hidden_dim, action_dim)
        self.log_std_linear = nn.Linear(hidden_dim, action_dim)
        
    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        mean = self.mean_linear(x)
        log_std = self.log_std_linear(x)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        
        return mean, log_std
    
    def sample(self, state):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        z = normal.rsample()  # 重参数化采样
        action = torch.tanh(z)  # 将动作限制在[-1,1]
        
        # 计算策略的对数概率
        log_prob = normal.log_prob(z)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        
        return action, log_prob

# Q值网络（Critic）
class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(Critic, self).__init__()
        
        # Q1架构
        self.fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        
        # Q2架构
        self.fc4 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc5 = nn.Linear(hidden_dim, hidden_dim)
        self.fc6 = nn.Linear(hidden_dim, 1)
        
    def forward(self, state, action):
        sa = torch.cat([state, action], 1)
        
        q1 = F.relu(self.fc1(sa))
        q1 = F.relu(self.fc2(q1))
        q1 = self.fc3(q1)
        
        q2 = F.relu(self.fc4(sa))
        q2 = F.relu(self.fc5(q2))
        q2 = self.fc6(q2)
        
        return q1, q2

# 经验回放池
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done
    
    def __len__(self):
        return len(self.buffer)

# SAC算法主体
class SAC:
    def __init__(self, state_dim, action_dim, hidden_dim=256, lr=3e-4, alpha=0.2, 
                 gamma=0.99, tau=0.005, buffer_capacity=1000000, batch_size=256):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.alpha = alpha
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        
        # 初始化网络
        self.actor = Actor(state_dim, action_dim, hidden_dim).to(device)
        self.critic = Critic(state_dim, action_dim, hidden_dim).to(device)
        self.target_critic = Critic(state_dim, action_dim, hidden_dim).to(device)
        
        # 复制参数到目标网络
        for target_param, param in zip(self.target_critic.parameters(), self.critic.parameters()):
            target_param.data.copy_(param.data)
        
        # 优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)
        
        # 经验回放池
        self.memory = ReplayBuffer(buffer_capacity)
        
    def select_action(self, state, evaluate=False):
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        if evaluate:
            _, _, action = self.actor.sample(state)
        else:
            action, _ = self.actor.sample(state)
        return action.detach().cpu().numpy()[0]
    
    def update(self):
        if len(self.memory) < self.batch_size:
            return
        
        # 从经验回放池中采样
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        states = torch.FloatTensor(states).to(device)
        actions = torch.FloatTensor(actions).to(device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(device)
        next_states = torch.FloatTensor(next_states).to(device)
        dones = torch.BoolTensor(dones).unsqueeze(1).to(device)
        
        # 计算目标Q值
        with torch.no_grad():
            next_action, next_log_prob = self.actor.sample(next_states)
            q1_next, q2_next = self.target_critic(next_states, next_action)
            q_min_next = torch.min(q1_next, q2_next)
            target_q = rewards + (1 - dones.float()) * self.gamma * (q_min_next - self.alpha * next_log_prob)
        
        # 计算当前Q值
        q1_current, q2_current = self.critic(states, actions)
        
        # 计算Critic损失
        critic_loss = F.mse_loss(q1_current, target_q) + F.mse_loss(q2_current, target_q)
        
        # 更新Critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        # 计算Actor损失
        new_action, log_prob = self.actor.sample(states)
        q1_new, q2_new = self.critic(states, new_action)
        q_min_new = torch.min(q1_new, q2_new)
        actor_loss = (self.alpha * log_prob - q_min_new).mean()
        
        # 更新Actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # 软更新目标网络
        for target_param, param in zip(self.target_critic.parameters(), self.critic.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
    
    def save(self, filename):
        torch.save(self.actor.state_dict(), filename + "_actor")
        torch.save(self.critic.state_dict(), filename + "_critic")
        
    def load(self, filename):
        self.actor.load_state_dict(torch.load(filename + "_actor"))
        self.critic.load_state_dict(torch.load(filename + "_critic"))
        self.target_critic.load_state_dict(self.critic.state_dict())

# 训练函数
def train_sac():
    try:
        # 创建环境
        env = gym.make("Pendulum-v1")
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        
        # 创建SAC代理
        sac = SAC(state_dim, action_dim)
        
        # 训练参数
        max_episodes = 100
        max_steps = 200
        scores_deque = deque(maxlen=100)
        scores = []
        
        print("开始训练SAC算法...")
        for episode in range(max_episodes):
            # 处理不同版本gym的reset返回值
            state_info = env.reset()
            if isinstance(state_info, tuple):
                state = state_info[0]  # 新版本gym返回 (observation, info)
            else:
                state = state_info  # 旧版本gym只返回observation
            
            episode_score = 0
            
            for step in range(max_steps):
                # 选择动作
                action = sac.select_action(state)
                # 执行动作
                step_result = env.step(action * 2)  # Pendulum动作范围是[-2,2]
                
                # 处理不同版本gym的step返回值
                if len(step_result) == 4:
                    next_state, reward, done, _ = step_result
                else:
                    next_state, reward, terminated, truncated, _ = step_result
                    done = terminated or truncated
                
                # 存储经验
                sac.memory.push(state, action, reward, next_state, done)
                
                # 更新网络
                sac.update()
                
                state = next_state
                episode_score += reward
                
                if done:
                    break
            
            scores_deque.append(episode_score)
            scores.append(episode_score)
            
            if episode % 10 == 0:
                print(f"Episode: {episode}, Average Score: {np.mean(scores_deque):.2f}")
        
        print("训练完成！")
        return sac, scores
    
    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        print("请确保已正确安装所有依赖库")
        return None, []

# 主函数
if __name__ == "__main__":
    print("SAC算法实现")
    print("设备:", device)
    
    # 训练SAC代理
    agent, scores = train_sac()
    
    if agent is not None:
        # 保存模型
        agent.save("sac_pendulum")
        print("模型已保存为 sac_pendulum_actor 和 sac_pendulum_critic")
    else:
        print("训练失败，请检查环境配置")