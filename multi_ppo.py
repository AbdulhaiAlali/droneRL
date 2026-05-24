import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import time
import matplotlib.pyplot as plt
from multi_environment import BirdsEyeDroneEnv

# ==========================================
# 1. The Actor-Critic Network (Unchanged)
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
# 2. Rollout Buffer (Unchanged)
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
# 3. The PPO Agent (MODIFIED FOR 1 SHARED BRAIN)
# ==========================================
class PPOAgent:
    # Added num_agents to the initialization
    def __init__(self, state_dim, action_dim, num_agents, lr_actor=3e-4, lr_critic=1e-3, gamma=0.99, K_epochs=4, eps_clip=0.2):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.num_agents = num_agents
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Create a separate buffer for EACH agent to prevent mixing timelines
        self.buffers = [RolloutBuffer() for _ in range(num_agents)]

        # 1 SHARED BRAIN for all agents
        self.policy = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam([
            {'params': self.policy.actor.parameters(), 'lr': lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': lr_critic}
        ])

        self.policy_old = ActorCritic(state_dim, action_dim).to(self.device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        self.MseLoss = nn.MSELoss()

    def act(self, state, agent_id):
        """Chooses an action and saves it to the specific agent's buffer."""
        with torch.no_grad():
            state = torch.FloatTensor(state).to(self.device)
            action, action_logprob, state_val = self.policy_old.act(state)
            
        self.buffers[agent_id].states.append(state)
        self.buffers[agent_id].actions.append(action)
        self.buffers[agent_id].logprobs.append(action_logprob)
        self.buffers[agent_id].state_values.append(state_val)

        return action.item()

    def learn(self):
        """Calculates advantages per agent, then updates the shared network with all data."""
        all_rewards = []
        all_old_states = []
        all_old_actions = []
        all_old_logprobs = []
        all_old_state_values = []

        # 1. Calculate standard discounted returns FOR EACH AGENT separately
        for agent_id in range(self.num_agents):
            buffer = self.buffers[agent_id]
            rewards = []
            discounted_reward = 0
            
            for reward, is_terminal in zip(reversed(buffer.rewards), reversed(buffer.is_terminals)):
                if is_terminal:
                    discounted_reward = 0
                discounted_reward = reward + (self.gamma * discounted_reward)
                rewards.insert(0, discounted_reward)
                
            all_rewards.extend(rewards)
            all_old_states.extend(buffer.states)
            all_old_actions.extend(buffer.actions)
            all_old_logprobs.extend(buffer.logprobs)
            all_old_state_values.extend(buffer.state_values)

        # Normalize the combined rewards for stability
        rewards = torch.tensor(all_rewards, dtype=torch.float32).to(self.device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)

        # Convert combined buffer lists to unified tensors
        old_states = torch.squeeze(torch.stack(all_old_states, dim=0)).detach().to(self.device)
        old_actions = torch.squeeze(torch.stack(all_old_actions, dim=0)).detach().to(self.device)
        old_logprobs = torch.squeeze(torch.stack(all_old_logprobs, dim=0)).detach().to(self.device)
        old_state_values = torch.squeeze(torch.stack(all_old_state_values, dim=0)).detach().to(self.device)

        # Calculate Advantages
        advantages = rewards.detach() - old_state_values.detach()

        # 2. Update the shared network K times using the massive combined batch
        for _ in range(self.K_epochs):
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            state_values = torch.squeeze(state_values)
            
            ratios = torch.exp(logprobs - old_logprobs.detach())

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            
            loss = -torch.min(surr1, surr2) + 0.5 * self.MseLoss(state_values, rewards) - 0.01 * dist_entropy
            
            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()
            
        # Copy new weights to the old policy and clear all buffers
        self.policy_old.load_state_dict(self.policy.state_dict())
        for buffer in self.buffers:
            buffer.clear()

    def save(self, filename="shared_brain_ppo.pth"):
        checkpoint = {
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict()
        }
        torch.save(checkpoint, filename)
        print(f"--> Shared Brain PPO Checkpoint saved to {filename}")

    def load(self, filename="shared_brain_ppo.pth"):
        try:
            checkpoint = torch.load(filename)
            self.policy.load_state_dict(checkpoint['policy_state_dict'])
            self.policy_old.load_state_dict(checkpoint['policy_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print(f"--> Shared Brain PPO Checkpoint loaded from {filename}")
            return True
        except FileNotFoundError:
            print(f"--> No checkpoint found at {filename}. Starting fresh.")
            return False

# ==========================================
# 4. The Training Loop (MODIFIED FOR 1 SHARED BRAIN)
# ==========================================
def train_ppo(env, agent, num_agents, max_episodes=5000, max_steps=200, update_timestep=1000, render_every=100, save_every=500):
    time_step = 0
    reward_history = []
    
    for episode in range(1, max_episodes + 1):
        states, _ = env.reset()
        total_reward = 0
        render_this_ep = (episode % render_every == 0)
        
        for step in range(max_steps):
            if render_this_ep:
                env.render()
                
            actions = {}
            # Ask the SHARED brain for actions, passing the agent_id to route to the right buffer
            for i in range(num_agents):
                actions[i] = agent.act(states[i], agent_id=i)
            
            next_states, rewards, dones, _, _ = env.step(actions)
            
            # Save rewards/dones directly into the shared agent's separated buffers
            for i in range(num_agents):
                agent.buffers[i].rewards.append(rewards[i])
                agent.buffers[i].is_terminals.append(dones[i])
            
            time_step += 1
            states = next_states
            total_reward += sum(rewards.values()) 
            
            # PPO Updates the shared network
            if time_step % update_timestep == 0:
                agent.learn()
                
            if dones["__all__"]:
                if render_this_ep:
                    env.render()
                    time.sleep(0.5)
                break
                
        reward_history.append(total_reward)
        
        if episode % 10 == 0:
            avg_reward = np.mean(reward_history[-10:])
            print(f"Episode: {episode}/{max_episodes} | Avg Combined Reward (last 10): {avg_reward:.1f}")
            
        if episode % save_every == 0:
            agent.save(f"shared_brain_ep{episode}.pth")
            
    return reward_history

# ==========================================
# Execution (MODIFIED)
# ==========================================
if __name__ == "__main__":
    
    env = BirdsEyeDroneEnv(
        num_agents=2, 
        num_boxes=2, 
        grid_size=12, 
        num_trees=6, 
        num_birds=0, 
        num_dogs=0, 
        random_layout=False, 
        moving_birds=False, 
        moving_dogs=False
    )
    
    num_agents = 2
    states, _ = env.reset()
    state_dim = len(states[0]) 
    
    try:
        action_dim = env.action_space[0].n
    except (TypeError, AttributeError, IndexError):
        action_dim = env.action_space.n
    
    # Initialize ONE Shared Brain instead of a list
    agent = PPOAgent(state_dim, action_dim, num_agents=num_agents, lr_actor=3e-4, lr_critic=1e-3, gamma=0.99, K_epochs=10, eps_clip=0.2)
    
    LOAD_CHECKPOINT = True 
    if LOAD_CHECKPOINT:
        agent.load("shared_brain_final.pth") 
        
    print(f"Starting Multi-Agent PPO Training with a SHARED BRAIN controlling {num_agents} agents...")
    
    # Train using the single agent
    rewards = train_ppo(env, agent, num_agents, max_episodes=20000, max_steps=200, update_timestep=1000, render_every=10000, save_every=2000)
    
    # Save to 1 file
    agent.save("shared_brain_final.pth")
    print("Training Complete!")
    
    # Plot Results
    plt.plot(rewards)
    plt.title("Multi-Agent PPO (Shared Brain)")
    plt.xlabel("Episode")
    plt.ylabel("Combined Total Reward")
    plt.grid(True)
    plt.show()