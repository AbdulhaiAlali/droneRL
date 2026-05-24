import torch
import time
from multi_environment import BirdsEyeDroneEnv
from multi_ppo import PPOAgent

# ==========================================
# MULTI-AGENT INFERENCE LOOP (SHARED BRAIN)
# ==========================================
def play_multi_agent_ppo(model_path, num_episodes=5, num_agents=2, num_boxes=5, random_layout=False, moving_birds=False, moving_dogs=False):
    print("\n--- INITIALIZING MULTI-AGENT PPO INFERENCE ---")
    
    # 1. Init Environment
    env = BirdsEyeDroneEnv(
        num_agents=num_agents, 
        num_boxes=num_boxes, 
        grid_size=12, 
        num_trees=6, 
        num_birds=0 if not moving_birds else 3, 
        num_dogs=0 if not moving_dogs else 3, 
        random_layout=random_layout, 
        moving_birds=moving_birds, 
        moving_dogs=moving_dogs
    )
    
    states, _ = env.reset()
    state_dim = len(states[0]) 
    try:
        action_dim = env.action_space[0].n
    except:
        action_dim = env.action_space.n
    
    # 2. Init ONE Shared Agent
    # Notice we pass num_agents to match the new constructor, even though 
    # we won't strictly use the rollout buffers during inference.
    agent = PPOAgent(state_dim, action_dim, num_agents=num_agents)
    
    success = agent.load(model_path)
    if not success:
        print(f"\nAborting inference. Could not find {model_path}!")
        return
        
    # Put the PyTorch network into evaluation mode (turns off exploration mechanics like dropout if they existed)
    agent.policy.eval()
    
    layout_str = "Randomized" if random_layout else "Fixed"
    print(f"\nShared model loaded! Starting {num_episodes} test flights...")
    print(f"Testing on: {layout_str} Layout | {num_agents} Agents | {num_boxes} Boxes\n")

    # 3. Play Loop
    for ep in range(1, num_episodes + 1):
        states, _ = env.reset()
        done = False
        total_team_reward = 0
        step = 0
        
        while not done:
            env.render()
            
            actions = {}
            for i in range(num_agents):
                # Ask the SHARED brain for the ARGMAX (deterministic best action)
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(states[i]).to(agent.device)
                    action_probs = agent.policy.actor(state_tensor)
                    best_action = torch.argmax(action_probs).item()
                    actions[i] = best_action
            
            states, rewards, dones, _, _ = env.step(actions)
            total_team_reward += sum(rewards.values())
            step += 1
            
            time.sleep(0.04) 
            done = dones["__all__"]
            
            # Prevent infinite loops if the agents get stuck
            if step > 300:
                print(f"Flight {ep} timed out.")
                break
                
        all_delivered = all(b['status'] == 2 for b in env.boxes)
        
        if all_delivered:
            print(f"PPO Flight {ep}: 🟢 TEAM MISSION ACCOMPLISHED | Total Reward: {total_team_reward:.1f}")
        else:
            print(f"PPO Flight {ep}: 🔴 MISSION FAILED | Total Reward: {total_team_reward:.1f}")
            
        for i in range(num_agents):
            print(f"    -> Drone {i} Status: {env.drones[i]['status']}")
            
        time.sleep(1.5)

# ==========================================
# EXECUTION BLOCK
# ==========================================
if __name__ == "__main__":
    
    # Just the single file name now
    PPO_MODEL_FILE = "shared_brain_final.pth"
    
    NUM_TEST_FLIGHTS = 5
    NUM_AGENTS = 2 # Updated to 2 to test the shared brain
    NUM_BOXES = 2
    
    # Must match what your model was trained on!
    RANDOM_LAYOUT = False
    MOVING_BIRDS = False
    MOVING_DOGS = False
    
    play_multi_agent_ppo(
        model_path=PPO_MODEL_FILE,
        num_episodes=NUM_TEST_FLIGHTS,
        num_agents=NUM_AGENTS,
        num_boxes=NUM_BOXES,
        random_layout=RANDOM_LAYOUT,
        moving_birds=MOVING_BIRDS,
        moving_dogs=MOVING_DOGS
    )