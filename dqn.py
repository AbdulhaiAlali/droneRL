import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import time
import matplotlib.pyplot as plt
from environment import BirdsEyeDroneEnv

# ==========================================
# 1. The Neural Network (Dueling Architecture)
# ==========================================
class DuelingQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DuelingQNetwork, self).__init__()
        
        # Shared feature layer
        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU()
        )
        
        # Value Stream (How good is the state?)
        self.value_stream = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        # Advantage Stream (How good is this specific action?)
        self.advantage_stream = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        features = self.feature_layer(x)
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        
        # Recombine streams (Subtracting the mean keeps math stable)
        q_values = values + (advantages - advantages.mean(dim=1, keepdim=True))
        return q_values

# ==========================================
# 2. The Replay Buffer (UPGRADED CAPACITY)
# ==========================================
class ReplayBuffer:
    # Increased to 500,000 to prevent Catastrophic Forgetting at late episodes
    def __init__(self, capacity=500000): 
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)

# ==========================================
# 3. The DQN Agent
# ==========================================
class DQNAgent:
    # Slightly lower learning rate (5e-4) for long-term stability
    def __init__(self, state_dim, action_dim, lr=5e-4, gamma=0.99, batch_size=256):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        
        # Epsilon-Greedy exploration parameters
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.9992
        
        # Device configuration
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Agent using device: {self.device}")

        # Initialize Networks
        self.policy_net = DuelingQNetwork(state_dim, action_dim).to(self.device)
        self.target_net = DuelingQNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.memory = ReplayBuffer()

    def act(self, state, training=True):
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_dim)
            
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            return q_values.argmax().item()

    def learn(self):
        if len(self.memory) < self.batch_size:
            return 0.0

        state, action, reward, next_state, done = self.memory.sample(self.batch_size)

        state = torch.FloatTensor(state).to(self.device)
        action = torch.LongTensor(action).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        done = torch.FloatTensor(done).to(self.device)

        # 1. Current Q values
        q_values = self.policy_net(state)
        current_q = q_values.gather(1, action.unsqueeze(1)).squeeze(1)

        # 2. Target Q values (Double DQN)
        with torch.no_grad():
            best_next_actions = self.policy_net(next_state).argmax(1).unsqueeze(1)
            max_next_q = self.target_net(next_state).gather(1, best_next_actions).squeeze(1)
            target_q = reward + (1 - done) * self.gamma * max_next_q

        # 3. Huber Loss
        loss = nn.SmoothL1Loss()(current_q, target_q)

        # 4. Backpropagation with Gradient Clipping
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0) 
        self.optimizer.step()

        return loss.item()

    def update_target_network(self, tau=0.005):
        for target_param, policy_param in zip(self.target_net.parameters(), self.policy_net.parameters()):
            target_param.data.copy_(tau * policy_param.data + (1.0 - tau) * target_param.data)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, filename="drone_dqn_checkpoint.pth"):
        checkpoint = {
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon
        }
        torch.save(checkpoint, filename)
        print(f"--> Checkpoint saved to {filename}")

    def load(self, filename="drone_dqn_checkpoint.pth"):
        try:
            checkpoint = torch.load(filename)
            self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
            self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.epsilon = checkpoint['epsilon']
            print(f"--> Checkpoint loaded from {filename} (Resuming with Epsilon: {self.epsilon:.2f})")
            return True
        except FileNotFoundError:
            print(f"--> No checkpoint found at {filename}. Starting fresh.")
            return False

# ==========================================
# 4. The Training Loop
# ==========================================
def train_dqn(env, agent, episodes=5000, max_steps=200, render_every=50, save_every=500):
    reward_history = []
    
    for episode in range(1, episodes + 1):
        state, _ = env.reset()
        total_reward = 0
        
        render_this_ep = (episode % render_every == 0)
        
        for step in range(max_steps):
            if render_this_ep:
                env.render()
                
            action = agent.act(state, training=True)
            next_state, reward, done, _, _ = env.step(action)
            
            agent.memory.push(state, action, reward, next_state, done)
            loss = agent.learn()
            agent.update_target_network()
            
            state = next_state
            total_reward += reward
            
            if done:
                if render_this_ep:
                    env.render()
                    time.sleep(0.5)
                break
                
        agent.decay_epsilon()
        reward_history.append(total_reward)
        
        if episode % 10 == 0:
            avg_reward = np.mean(reward_history[-10:])
            print(f"Episode: {episode}/{episodes} | Avg Reward (last 10): {avg_reward:.1f} | Epsilon: {agent.epsilon:.2f}")

        if episode % save_every == 0:
            agent.save(f"drone_dqn_ep{episode}.pth")

    return reward_history

# ==========================================
# Execution
# ==========================================
if __name__ == "__main__":
    env = BirdsEyeDroneEnv(grid_size=12, num_trees=6, num_birds=5, num_dogs=5, random_layout=False, moving_birds=True, moving_dogs=True)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    agent = DQNAgent(state_dim, action_dim)
    
    LOAD_CHECKPOINT = False 
    if LOAD_CHECKPOINT:
        agent.load("drone_dqn_ep500.pth") 
    
    print("Starting D3QN Training...")
    rewards = train_dqn(env, agent, episodes=10000, max_steps=200, render_every=10000, save_every=2000)
    
    agent.save("drone_dqn_final.pth")
    print("Training Complete!")
    
    plt.plot(rewards)
    plt.title("Dueling Double DQN Drone Delivery Training")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.grid(True)
    plt.show()