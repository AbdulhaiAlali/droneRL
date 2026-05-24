import torch
import time
import numpy as np
from environment import BirdsEyeDroneEnv
from dqn import DQNAgent
from ppo import PPOAgent
# ==========================================
# DQN INFERENCE FUNCTION
# ==========================================
def play_dqn_inference(model_path, num_episodes=5, random_layout=True, moving_birds=True, moving_dogs=True):
    print("\n--- INITIALIZING DQN INFERENCE ---")
    
    # 1. Init Environment with passed parameters
    env = BirdsEyeDroneEnv(
        grid_size=12, num_trees=6, num_birds=3, num_dogs=0, 
        random_layout=random_layout, moving_birds=moving_birds, moving_dogs=moving_dogs
    )
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # 2. Init Agent and Load Weights
    agent = DQNAgent(state_dim, action_dim)
    success = agent.load(model_path)
    if not success:
        print(f"ERROR: Could not load DQN model at {model_path}")
        return

    agent.policy_net.eval() # Set network to evaluation mode
    
    layout_str = "Randomized" if random_layout else "Fixed"
    birds_str = "Moving" if moving_birds else "Static"
    print(f"DQN Model loaded! Starting {num_episodes} test flights...")
    print(f"Testing on: {layout_str} Layout | {birds_str} Birds\n")

    # 3. The Test Loop
    for ep in range(1, num_episodes + 1):
        state, _ = env.reset()
        done = False
        total_reward = 0
        
        while not done:
            env.render()
            
            # Action Selection: training=False disables epsilon exploration
            action = agent.act(state, training=False)
            
            state, reward, done, _, _ = env.step(action)
            total_reward += reward
            time.sleep(0.04) # Slow down for viewing
            
        if "SUCCESS" in env.status:
            print(f"DQN Flight {ep}: 🟢 MISSION ACCOMPLISHED | Reward: {total_reward:.1f}")
        else:
            print(f"DQN Flight {ep}: 🔴 {env.status} | Reward: {total_reward:.1f}")
            
        time.sleep(1.5)

# ==========================================
# PPO INFERENCE FUNCTION
# ==========================================
def play_ppo_inference(model_path, num_episodes=5, random_layout=True, moving_birds=True, moving_dogs=True):
    print("\n--- INITIALIZING PPO INFERENCE ---")
    
    # 1. Init Environment with passed parameters
    env = BirdsEyeDroneEnv(
        grid_size=12, num_trees=6, num_birds=7, num_dogs=7,
        random_layout=random_layout, moving_birds=moving_birds,moving_dogs=moving_dogs
    )
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # 2. Init Agent and Load Weights
    agent = PPOAgent(state_dim, action_dim)
    success = agent.load(model_path)
    if not success:
        print(f"ERROR: Could not load PPO model at {model_path}")
        return

    agent.policy.eval() # Set network to evaluation mode
    
    layout_str = "Randomized" if random_layout else "Fixed"
    birds_str = "Moving" if moving_birds else "Static"
    print(f"PPO Model loaded! Starting {num_episodes} test flights...")
    print(f"Testing on: {layout_str} Layout | {birds_str} Birds\n")

    # 3. The Test Loop
    for ep in range(1, num_episodes + 1):
        state, _ = env.reset()
        done = False
        total_reward = 0
        
        while not done:
            env.render()
            
            # Action Selection: Deterministic (no probability sampling)
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).to(agent.device)
                action_probs = agent.policy.actor(state_tensor)
                best_action = torch.argmax(action_probs).item()
            
            state, reward, done, _, _ = env.step(best_action)
            total_reward += reward
            time.sleep(0.04) 
            
        if "SUCCESS" in env.status:
            print(f"PPO Flight {ep}: 🟢 MISSION ACCOMPLISHED | Reward: {total_reward:.1f}")
        else:
            print(f"PPO Flight {ep}: 🔴 {env.status} | Reward: {total_reward:.1f}")
            
        time.sleep(1.5)

# ==========================================
# EXECUTION BLOCK
# ==========================================
if __name__ == "__main__":
    # Point these to your saved checkpoints
    DQN_MODEL_FILE = "drone_dqn_ep6000.pth"
    PPO_MODEL_FILE = "drone_ppo_final.pth"
    
    # ======================================
    # ENVIRONMENT TOGGLES
    # ======================================
    # Set to False to test if the agent can beat the exact path it memorized.
    # Set to True to test if it generalized its knowledge to new layouts.
    RANDOM_LAYOUT = False
    MOVING_BIRDS = True
    MOVING_DOGS= True
    
    NUM_TEST_FLIGHTS = 5
    
    # Choose which algorithm to test by uncommenting the one you want to run:
    
    # play_dqn_inference(DQN_MODEL_FILE, num_episodes=NUM_TEST_FLIGHTS, random_layout=RANDOM_LAYOUT, moving_birds=MOVING_BIRDS)
    
    play_ppo_inference(DQN_MODEL_FILE, num_episodes=NUM_TEST_FLIGHTS, random_layout=RANDOM_LAYOUT, moving_birds=MOVING_BIRDS,moving_dogs=MOVING_DOGS)