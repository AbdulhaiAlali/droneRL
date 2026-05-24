# Drone Delivery RL


A reinforcement learning project where a drone learns to navigate a 3D environment, pick up a package, and deliver it to a target — while avoiding birds, jumping dogs, and trees.

Two algorithms are implemented and compared: **DQN** (Dueling Double DQN) and **PPO** (Proximal Policy Optimization).

---

## Project Structure

```
├── environment.py   # Gymnasium environment with Pygame 3D rendering
├── dqn.py           # Dueling Double DQN agent + training loop
├── ppo.py           # PPO Actor-Critic agent + training loop
├── play.py          # Inference / visualization script for trained models
└── requirements.txt
```

---

## Environment

The drone operates on a **12×12 3D grid** rendered in an isometric Pygame view.

| Element | Description |
|---------|-------------|
| Drone | The agent. Starts airborne, must pick up and deliver a package. |
| Package | Pickup object on the ground. |
| Target | Delivery zone marked by a crosshair. |
| Trees | Static obstacles of varying height. |
| Birds | Flying obstacles that move horizontally. |
| Dogs | Ground-based obstacles that jump with simulated gravity. |

### Action Space (7 discrete actions)
Move in 6 directions (±X, ±Y, ±Z) + hover in place.

### Observation Space
A flat vector containing: drone position, package position, target position, relative vector to target, tree positions/sizes, dog positions, and a carrying-package flag.

### Toggles
- `random_layout` — randomize or fix positions of all objects each episode
- `moving_birds` — enable/disable bird movement
- `moving_dogs` — enable/disable dog jumping

---

## Algorithms

### DQN — Dueling Double DQN (`dqn.py`)
- **Architecture:** Dueling Q-Network (separate value and advantage streams)
- **Replay Buffer:** 500,000 capacity to prevent catastrophic forgetting
- **Exploration:** ε-greedy with decay (`ε_min = 0.05`, `decay = 0.9992`)
- **Stability:** Soft target network updates (τ = 0.005), gradient clipping, Huber loss
- **Best for:** Simpler environments (fewer birds/dogs)

### PPO — Proximal Policy Optimization (`ppo.py`)
- **Architecture:** Actor-Critic with shared Tanh hidden layers (64 units)
- **Updates:** Every 1,000 timesteps over K=10 epochs on the same batch
- **Loss:** Clipped surrogate objective + MSE critic loss − entropy bonus
- **Best for:** Complex environments (more birds/dogs, random layouts)

---

## Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train DQN

```bash
python dqn.py
```

Checkpoints are saved every 2,000 episodes (`drone_dqn_ep2000.pth`, etc.). Final model saved as `drone_dqn_final.pth`.

### 3. Train PPO

```bash
python ppo.py
```

Final model saved as `drone_ppo_final.pth`.

### 4. Watch a Trained Agent

Edit the paths and toggles at the bottom of `play.py`, then:

```bash
python play.py
```

Key settings in `play.py`:

```python
DQN_MODEL_FILE = "drone_dqn_ep6000.pth"
PPO_MODEL_FILE = "drone_ppo_final.pth"

RANDOM_LAYOUT = False   # True = new layout every episode
MOVING_BIRDS  = True
MOVING_DOGS   = True
NUM_TEST_FLIGHTS = 5
```

Uncomment the function you want to run at the bottom of the file.

---

## Training Configuration

| Hyperparameter | DQN | PPO |
|---|---|---|
| Learning rate | 5e-4 | Actor 3e-4 / Critic 1e-3 |
| Discount (γ) | 0.99 | 0.99 |
| Batch size | 256 | Full rollout |
| Update frequency | Every step | Every 1,000 steps |
| Clip range (ε) | — | 0.2 |
| K epochs | — | 10 |
| Max steps/episode | 200 | 200 |

---

## Output

Both training scripts produce a **reward-vs-episode plot** at the end of training via Matplotlib.

Terminal output during training:
```
Episode: 100/10000 | Avg Reward (last 10): -18.4 | Epsilon: 0.91   # DQN
Episode: 100/10000 | Avg Reward (last 10): -12.1                    # PPO
```

---

## Tips

- Start with `random_layout=False` to verify the agent can learn a fixed path before generalizing.
- PPO handles denser obstacle configurations (7+ birds, 7+ dogs) more reliably than DQN.
- If DQN reward degrades after many episodes, the large replay buffer (500k) helps retain early memories.
- Reduce `render_every` during training to watch the agent periodically (costs ~15% speed).

---

## Author
**Department of Advanced Computing Sciences**
**Maastricht University**
**Master in Artificial Intelligence**
**Abdulhai Alali**

This custom Drone Delivery Reinforcement Learning environment, including the 3D simulation, rendering system, and reinforcement learning implementations (DQN and PPO) was created by Abdulhai Alali.