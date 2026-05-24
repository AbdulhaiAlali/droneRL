import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import time
import matplotlib.pyplot as plt
from environment import BirdsEyeDroneEnv

# ==========================================
# 1. The Actor-Critic Network
# ==========================================
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        
        # ACTOR: Looks at the state and outputs probabilities for each action
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim),
            nn.Softmax(dim=-1) # Converts outputs to percentages that sum to 1.0
        )
        
        # CRITIC: Looks at the state and outputs a single number predicting the total future reward
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self):
        raise NotImplementedError

    def act(self, state):
        """Returns an action and its log probability, plus the critic's value."""
        action_probs = self.actor(state)
        dist = Categorical(action_probs)
        action = dist.sample()
        
        action_logprob = dist.log_prob(action)
        state_val = self.critic(state)

        return action.detach(), action_logprob.detach(), state_val.detach()

    def evaluate(self, state, action):
        """Used during training to evaluate how good the old actions were."""
        action_probs = self.actor(state)
        dist = Categorical(action_probs)
        
        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_values = self.critic(state)
        
        return action_logprobs, state_values, dist_entropy

# ==========================================
# 2. Rollout Buffer (Temporary Memory)
# ==========================================
class RolloutBuffer:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.state_values = []
        self.is_terminals = []
    
    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.state_values[:]
        del self.is_terminals[:]

# ==========================================
# 3. The PPO Agent
# ==========================================
class PPOAgent:
    def __init__(self, state_dim, action_dim, lr_actor=3e-4, lr_critic=1e-3, gamma=0.99, K_epochs=4, eps_clip=0.2):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"PPO Agent using device: {self.device}")

        self.buffer = RolloutBuffer()

        self.policy = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam([
            {'params': self.policy.actor.parameters(), 'lr': lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': lr_critic}
        ])

        # The "old" policy is used to calculate the ratio of change during updates
        self.policy_old = ActorCritic(state_dim, action_dim).to(self.device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        self.MseLoss = nn.MSELoss()

    def act(self, state):
        """Chooses an action using the current policy."""
        with torch.no_grad():
            state = torch.FloatTensor(state).to(self.device)
            action, action_logprob, state_val = self.policy_old.act(state)
            
        self.buffer.states.append(state)
        self.buffer.actions.append(action)
        self.buffer.logprobs.append(action_logprob)
        self.buffer.state_values.append(state_val)

        return action.item()

    def learn(self):
        """Calculates advantages and updates the neural networks."""
        # 1. Calculate standard discounted returns
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(self.buffer.rewards), reversed(self.buffer.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)
            
        # Normalize the rewards for stability
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)

        # Convert buffer lists to tensors
        old_states = torch.squeeze(torch.stack(self.buffer.states, dim=0)).detach().to(self.device)
        old_actions = torch.squeeze(torch.stack(self.buffer.actions, dim=0)).detach().to(self.device)
        old_logprobs = torch.squeeze(torch.stack(self.buffer.logprobs, dim=0)).detach().to(self.device)
        old_state_values = torch.squeeze(torch.stack(self.buffer.state_values, dim=0)).detach().to(self.device)

        # Calculate Advantages (How much better was the reward than the critic expected?)
        advantages = rewards.detach() - old_state_values.detach()

        # 2. Update the network K times using the same batch of data
        for _ in range(self.K_epochs):
            # Evaluate old actions using current policy
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            state_values = torch.squeeze(state_values)
            
            # Find the ratio (pi_theta / pi_theta__old)
            ratios = torch.exp(logprobs - old_logprobs.detach())

            # 3. The PPO Magic: Clipped Surrogate Loss
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            
            # Final Loss = Actor Loss + Critic Loss - Entropy Bonus (encourages exploration)
            loss = -torch.min(surr1, surr2) + 0.5 * self.MseLoss(state_values, rewards) - 0.01 * dist_entropy
            
            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()
            
        # Copy new weights to the old policy
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.buffer.clear()

    def save(self, filename="drone_ppo_checkpoint.pth"):
        checkpoint = {
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict()
        }
        torch.save(checkpoint, filename)
        print(f"--> PPO Checkpoint saved to {filename}")

    def load(self, filename="drone_ppo_checkpoint.pth"):
        try:
            checkpoint = torch.load(filename)
            self.policy.load_state_dict(checkpoint['policy_state_dict'])
            self.policy_old.load_state_dict(checkpoint['policy_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print(f"--> PPO Checkpoint loaded from {filename}")
            return True
        except FileNotFoundError:
            print(f"--> No checkpoint found at {filename}. Starting fresh.")
            return False

# ==========================================
# 4. The Training Loop (Modified for PPO)
# ==========================================
def train_ppo(env, agent, max_episodes=5000, max_steps=200, update_timestep=1000, render_every=100, save_every=500):
    time_step = 0
    reward_history = []
    
    for episode in range(1, max_episodes + 1):
        state, _ = env.reset()
        total_reward = 0
        render_this_ep = (episode % render_every == 0)
        
        for step in range(max_steps):
            if render_this_ep:
                env.render()
                
            # Act
            action = agent.act(state)
            next_state, reward, done, _, _ = env.step(action)
            
            # Store reward and done flag
            agent.buffer.rewards.append(reward)
            agent.buffer.is_terminals.append(done)
            
            time_step += 1
            state = next_state
            total_reward += reward
            
            # PPO Updates the network every N timesteps, NOT every episode
            if time_step % update_timestep == 0:
                agent.learn()
                
            if done:
                if render_this_ep:
                    env.render()
                    time.sleep(0.5)
                break
                
        reward_history.append(total_reward)
        
        # Logging
        if episode % 10 == 0:
            avg_reward = np.mean(reward_history[-10:])
            print(f"Episode: {episode}/{max_episodes} | Avg Reward (last 10): {avg_reward:.1f}")
            
        # Checkpointing
        if episode % save_every == 0:
            agent.save(f"drone_ppo_ep{episode}.pth")
            
    return reward_history

# ==========================================
# Execution
# ==========================================
if __name__ == "__main__":
    # Ensure you are importing BirdsEyeDroneEnv from your environment file
    # from drone_env import BirdsEyeDroneEnv 
    
    # 1. Initialize Environment
    # Start with fixed layout to prove the network can learn the path
    env = BirdsEyeDroneEnv(grid_size=12, num_trees=6, num_birds=10, num_dogs=10, random_layout=False, moving_birds=True, moving_dogs=True)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # 2. Initialize PPO Agent
    # PPO typically needs fewer hyperparameter adjustments than DQN
    agent = PPOAgent(state_dim, action_dim, lr_actor=3e-4, lr_critic=1e-3, gamma=0.99, K_epochs=10, eps_clip=0.2)
    
    # Optional: Load previous weights
    LOAD_CHECKPOINT = False 
    if LOAD_CHECKPOINT:
        agent.load("drone_ppo_ep5000.pth") 
        
    print("Starting PPO Training...")
    
    # 3. Train
    # Update network every 1000 steps. Max episode is 200 steps.
    rewards = train_ppo(env, agent, max_episodes=10000, max_steps=200, update_timestep=1000, render_every=10000, save_every=2000)
    
    agent.save("drone_ppo_final.pth")
    print("Training Complete!")
    
    # 4. Plot Results
    plt.plot(rewards)
    plt.title("PPO Drone Delivery Training")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.grid(True)
    plt.show()