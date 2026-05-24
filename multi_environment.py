import numpy as np
import pygame
import gymnasium as gym
from gymnasium import spaces
import time
import random
import sys
import math

# --- Configuration ---
SCREEN_WIDTH = 1100
SCREEN_HEIGHT = 750
GRID_SIZE = 12
FPS = 15

# --- Clean Tactical Colors ---
COLOR_SKY_TOP = (30, 80, 150)   
COLOR_SKY_BOT = (180, 210, 240)  
COLOR_GRASS = (40, 110, 40)      
COLOR_GRID = (30, 90, 30)       
COLOR_DRONE = (0, 255, 255)      
COLOR_DRONE_ROTOR = (255, 255, 255)
COLOR_BOX = (200, 120, 50)       
COLOR_DROP = (255, 200, 0)       
COLOR_TRUNK = (80, 50, 30)      
COLOR_LEAVES = (20, 100, 30)     
COLOR_LEAVES_OUTLINE = (10, 60, 15)
COLOR_LASER = (255, 255, 0)
COLOR_TEXT = (255, 255, 255)
COLOR_DOG = (139, 69, 19)        

class Tree:
    def __init__(self, pos=None, height=None, radius=None, grid_size=GRID_SIZE):
        if pos is not None:
            self.pos = np.array(pos)
            self.height = height
            self.radius = radius
        else:
            self.pos = np.array([random.uniform(1.5, grid_size - 1.5), random.uniform(1.5, grid_size - 1.5)])
            self.height = random.uniform(3.5, 6.0)
            self.radius = random.uniform(0.5, 0.8)

class Bird:
    def __init__(self, pos=None, vel=None, grid_size=GRID_SIZE):
        self.grid_size = grid_size
        if pos is not None:
            self.pos = np.array(pos, dtype=float)
            self.vel = np.array(vel, dtype=float)
        else:
            self.pos = np.array([random.uniform(1, grid_size-1), random.uniform(1, grid_size-1), random.uniform(3, 8)])
            self.vel = np.random.uniform(-0.15, 0.15, size=3)
            self.vel[2] = 0

    def move(self):
        self.pos += self.vel
        for i in range(2):
            if self.pos[i] <= 0 or self.pos[i] >= self.grid_size:
                self.vel[i] *= -1
                self.pos[i] = np.clip(self.pos[i], 0, self.grid_size)

class Dog:
    def __init__(self, pos=None, vel=None, grid_size=GRID_SIZE):
        self.grid_size = grid_size
        if pos is not None:
            self.pos = np.array(pos, dtype=float)
            self.vel = np.array(vel, dtype=float)
        else:
            self.pos = np.array([random.uniform(1, grid_size-1), random.uniform(1, grid_size-1), 0.0])
            self.vel = np.random.uniform(-0.15, 0.15, size=3)
            self.vel[2] = random.uniform(0.4, 0.8) 

    def move(self):
        self.pos[:2] += self.vel[:2]
        for i in range(2):
            if self.pos[i] <= 0 or self.pos[i] >= self.grid_size:
                self.vel[i] *= -1
                self.pos[i] = np.clip(self.pos[i], 0, self.grid_size)
        
        self.pos[2] += self.vel[2]
        self.vel[2] -= 0.08  
        
        if self.pos[2] <= 0:
            self.pos[2] = 0
            self.vel[2] = random.uniform(0.5, 0.9)  

class BirdsEyeDroneEnv(gym.Env):
    def __init__(self, num_agents=2, num_boxes=3, grid_size=GRID_SIZE, num_trees=6, num_birds=3, num_dogs=2, random_layout=True, moving_birds=True, moving_dogs=True):
        super().__init__()
        self.num_agents = num_agents
        self.num_boxes = num_boxes # NEW: Box parameter
        self.grid_size = grid_size
        self.num_trees = num_trees
        self.num_birds = num_birds
        self.num_dogs = num_dogs
        self.random_layout = random_layout 
        self.moving_birds = moving_birds
        self.moving_dogs = moving_dogs 
        
        self.action_space = spaces.Dict({
            i: spaces.Discrete(7) for i in range(self.num_agents)
        })
        
        # Obs Dim: Drone state (6) + Box states (7 * num_boxes) + Trees + Dogs + carrying flag (1)
        obs_dim = 6 + (7 * self.num_boxes) + (3 * self.num_trees) + (3 * self.num_dogs) + 1
        self.observation_space = spaces.Dict({
            i: spaces.Box(low=-100, high=100, shape=(obs_dim,), dtype=np.float32) for i in range(self.num_agents)
        })

        self.window = None
        self.clock = None
        
        # Camera Settings
        self.cam_yaw = math.radians(-20)   
        self.cam_pitch = math.radians(70) 
        self.scale = 45                    
        self.offset_x = SCREEN_WIDTH // 2
        self.offset_y = SCREEN_HEIGHT // 2 + 100

        self.max_history = 100 
        self.reset()

    def _get_distance_to_nearest_idle_box(self, drone_pos):
        idle_boxes = [b for b in self.boxes if b['status'] == 0]
        if not idle_boxes: return 0.0
        dists = [np.linalg.norm(drone_pos[:2] - b['pos'][:2]) + abs(drone_pos[2] - b['pos'][2]) for b in idle_boxes]
        return min(dists)

    def reset(self, seed=None):
        super().reset(seed=seed)
        
        # Initialize Boxes Pool
        self.boxes = []
        for b_idx in range(self.num_boxes):
            if self.random_layout:
                p_pos = np.array([random.randint(1, self.grid_size-2), random.randint(1, self.grid_size-2), 0.0])
                t_pos = np.array([random.randint(1, self.grid_size-2), random.randint(1, self.grid_size-2), 0.0])
                while np.linalg.norm(t_pos - p_pos) < 4:
                    t_pos = np.array([random.randint(1, self.grid_size-2), random.randint(1, self.grid_size-2), 0.0])
            else:
                p_pos = np.array([2.0 + (b_idx % 3) * 2.0, 2.0 + (b_idx // 3) * 2.0, 0.0])
                t_pos = np.array([9.0 - (b_idx % 2), 9.0 - (b_idx // 2), 0.0])

            self.boxes.append({
                'pos': p_pos,
                'target_pos': t_pos,
                'status': 0, # 0: Idle, 1: Carried, 2: Delivered
                'carrier': None
            })

        self.drones = {}
        for i in range(self.num_agents):
            if self.random_layout:
                drone_pos = np.array([random.uniform(2, self.grid_size-2), random.uniform(2, self.grid_size-2), 9.0])
            else:
                base_x = 2.0 + (i % 3) * 3.0
                base_y = 2.0 + (i // 3) * 3.0
                drone_pos = np.array([base_x, base_y, 9.0])

            self.drones[i] = {
                'pos': drone_pos,
                'vel': np.zeros(3),
                'carrying_box': None, # Index of the box being carried
                'status': "NAVIGATING",
                'total_reward': 0,
                'done': False,
                'alt_history': [drone_pos[2]],
                'rotor_angle': 0,
                'target_dist': self._get_distance_to_nearest_idle_box(drone_pos)
            }

        if self.random_layout:
            self.trees = [Tree(grid_size=self.grid_size) for _ in range(self.num_trees)]
            self.birds = [Bird(grid_size=self.grid_size) for _ in range(self.num_birds)]
            self.dogs = [Dog(grid_size=self.grid_size) for _ in range(self.num_dogs)] 
        else:
            fixed_trees_data = [
                {'pos': [4.0, 5.0], 'h': 6.0, 'r': 0.6}, {'pos': [7.0, 3.0], 'h': 5.0, 'r': 0.5},
                {'pos': [6.0, 8.0], 'h': 7.0, 'r': 0.7}, {'pos': [2.0, 8.0], 'h': 4.5, 'r': 0.4},
                {'pos': [8.0, 6.0], 'h': 5.5, 'r': 0.6}, {'pos': [5.0, 2.0], 'h': 4.0, 'r': 0.5}
            ]
            self.trees = [Tree(pos=t['pos'], height=t['h'], radius=t['r']) for t in fixed_trees_data[:self.num_trees]]
            while len(self.trees) < self.num_trees:
                self.trees.append(Tree(grid_size=self.grid_size))
            
            fixed_birds_data = [
                {'pos': [5.0, 5.0, 6.0], 'vel': [0.1, -0.1, 0.0]}, {'pos': [8.0, 2.0, 5.0], 'vel': [-0.1, 0.15, 0.0]}
            ]
            self.birds = [Bird(pos=b['pos'], vel=b['vel']) for b in fixed_birds_data[:self.num_birds]]
            while len(self.birds) < self.num_birds:
                self.birds.append(Bird(grid_size=self.grid_size))
            
            fixed_dogs_data = [
                {'pos': [3.0, 6.0, 0.0], 'vel': [0.1, 0.1, 0.6]}, {'pos': [7.0, 7.0, 0.0], 'vel': [-0.1, -0.05, 0.4]}
            ]
            self.dogs = [Dog(pos=d['pos'], vel=d['vel']) for d in fixed_dogs_data[:self.num_dogs]]
            while len(self.dogs) < self.num_dogs:
                self.dogs.append(Dog(grid_size=self.grid_size))

        self.steps = 0
        return self._get_obs(), {}

    def _get_single_obs(self, agent_id):
        tree_data = np.concatenate([[t.pos[0], t.pos[1], t.height] for t in self.trees]).flatten()
        dog_data = np.concatenate([[d.pos[0], d.pos[1], d.pos[2]] for d in self.dogs]).flatten() if self.num_dogs > 0 else np.array([])
        
        box_data = []
        for b in self.boxes:
            box_data.extend([b['pos'][0], b['pos'][1], b['pos'][2], b['target_pos'][0], b['target_pos'][1], b['target_pos'][2], float(b['status'])])
        box_data = np.array(box_data)

        d = self.drones[agent_id]
        return np.concatenate((
            d['pos'], d['vel'],
            box_data, tree_data, dog_data, [1.0 if d['carrying_box'] is not None else 0.0]
        )).astype(np.float32)

    def _get_obs(self):
        return {i: self._get_single_obs(i) for i in range(self.num_agents)}

    def step(self, action_dict):
        if self.window is not None:
            pygame.event.pump() # Flushes the OS event queue so it doesn't overflow

            
        self.steps += 1
        reward_dict = {}
        done_dict = {}
        
        if self.moving_birds:
            for b in self.birds: b.move()
        
        if self.moving_dogs:
            for d in self.dogs: d.move()

        for i in range(self.num_agents):
            d = self.drones[i]
            
            if d['done']:
                reward_dict[i] = 0.0
                done_dict[i] = True
                continue

            action = action_dict[i]
            d['rotor_angle'] = (d['rotor_angle'] + 30) % 360 
            reward = -0.5 
            
            # --- 1. APPLY PHYSICS ---
            accel = np.zeros(3)
            if action == 0: accel[0] += 0.4 
            elif action == 1: accel[0] -= 0.4 
            elif action == 2: accel[1] += 0.4 
            elif action == 3: accel[1] -= 0.4 
            elif action == 4: accel[2] += 0.4 
            elif action == 5: accel[2] -= 0.4 
            
            d['vel'] += accel
            d['vel'] *= 0.85 
            d['pos'] += d['vel']

            if d['pos'][2] <= 0:
                d['pos'][2] = 0
                d['vel'][2] = 0

            # Lethal Boundaries
            if (np.any(d['pos'][:2] <= 0) or np.any(d['pos'][:2] >= self.grid_size) or d['pos'][2] > 12): 
                d['status'] = "BOUNDARY CRASH!"
                d['done'] = True
                reward -= 100
            else:
                # --- 2. REWARD SHAPING FOR MOVEMENT ---
                if d['carrying_box'] is None:
                    new_dist = self._get_distance_to_nearest_idle_box(d['pos'])
                    reward += (d['target_dist'] - new_dist) * 3.0
                    d['target_dist'] = new_dist
                else:
                    target_pos = self.boxes[d['carrying_box']]['target_pos']
                    new_dist = np.linalg.norm(d['pos'][:2] - target_pos[:2]) + abs(d['pos'][2] - target_pos[2])
                    reward += (d['target_dist'] - new_dist) * 5.0
                    d['target_dist'] = new_dist

            d['alt_history'].append(d['pos'][2])
            if len(d['alt_history']) > self.max_history:
                d['alt_history'].pop(0)

            # --- 3. COLLISIONS ---
            if not d['done']:
                for t in self.trees:
                    if np.linalg.norm(d['pos'][:2] - t.pos) < (t.radius + 0.3) and d['pos'][2] < t.height:
                        d['status'] = "TREE CRASH!"; d['done'] = True; reward -= 100

                for b in self.birds:
                    if np.linalg.norm(d['pos'] - b.pos) < 0.8:
                        d['status'] = "BIRD STRIKE!"; d['done'] = True; reward -= 100
                
                for dog in self.dogs:
                    if np.linalg.norm(d['pos'] - dog.pos) < 0.8:
                        d['status'] = "DOG STRIKE!"; d['done'] = True; reward -= 100
                
                for j in range(self.num_agents):
                    if i != j and not self.drones[j]['done']:
                        if np.linalg.norm(d['pos'] - self.drones[j]['pos']) < 0.8:
                            d['status'] = "DRONE CRASH!"; d['done'] = True; reward -= 100

            # --- 4. LOGISTICS (POOL MANAGEMENT) ---
            if not d['done']:
                if d['carrying_box'] is None:
                    # Look for idle boxes to pick up
                    for b_idx, box in enumerate(self.boxes):
                        if box['status'] == 0:
                            if np.linalg.norm(d['pos'][:2] - box['pos'][:2]) < 0.8 and d['pos'][2] < 0.5:
                                box['status'] = 1
                                box['carrier'] = i
                                d['carrying_box'] = b_idx
                                d['status'] = f"PICKED UP B{b_idx}"
                                d['target_dist'] = np.linalg.norm(d['pos'][:2] - box['target_pos'][:2]) + abs(d['pos'][2] - box['target_pos'][2])
                                reward += 50
                                break
                else:
                    # Transporting a specific box
                    box = self.boxes[d['carrying_box']]
                    box['pos'] = d['pos'].copy()
                    box['pos'][2] -= 0.5 
                    
                    if np.linalg.norm(d['pos'][:2] - box['target_pos'][:2]) < 0.8 and d['pos'][2] < 0.5:
                        box['status'] = 2 # Delivered
                        box['carrier'] = None
                        d['carrying_box'] = None
                        d['status'] = "DELIVERY SUCCESS!"
                        d['target_dist'] = self._get_distance_to_nearest_idle_box(d['pos'])
                        reward += 100

            d['total_reward'] += reward
            reward_dict[i] = reward
            done_dict[i] = d['done']

        # Global Done Condition: All drones crashed, OR all boxes delivered!
        all_drones_crashed = all(d['done'] for d in self.drones.values())
        all_boxes_delivered = all(b['status'] == 2 for b in self.boxes)
        done_dict["__all__"] = all_drones_crashed or all_boxes_delivered

        return self._get_obs(), reward_dict, done_dict, False, {}

    def project_3d(self, x, y, z):
        cx = x - self.grid_size / 2
        cy = y - self.grid_size / 2
        cz = z
        x_yaw = cx * math.cos(self.cam_yaw) - cy * math.sin(self.cam_yaw)
        y_yaw = cx * math.sin(self.cam_yaw) + cy * math.cos(self.cam_yaw)
        y_pitch = y_yaw * math.cos(self.cam_pitch) - cz * math.sin(self.cam_pitch)
        depth = y_yaw * math.sin(self.cam_pitch) + cz * math.cos(self.cam_pitch)
        sx = int(x_yaw * self.scale + self.offset_x)
        sy = int(y_pitch * self.scale + self.offset_y)
        return sx, sy, depth

    def draw_shadow(self, surface, x, y, radius, alpha=100):
        sx, sy, _ = self.project_3d(x, y, 0)
        shadow_surf = pygame.Surface((radius*2, radius), pygame.SRCALPHA)
        pygame.draw.ellipse(shadow_surf, (0, 0, 0, alpha), (0, 0, radius*2, radius))
        surface.blit(shadow_surf, (sx - radius, sy - radius//2))

    def handle_camera(self):
        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT]:  self.cam_yaw -= 0.05
        if keys[pygame.K_RIGHT]: self.cam_yaw += 0.05
        if keys[pygame.K_UP]:    self.cam_pitch += 0.05
        if keys[pygame.K_DOWN]:  self.cam_pitch -= 0.05
        self.cam_pitch = max(0.0, min(self.cam_pitch, math.pi/2 - 0.1))

    def draw_live_graph(self):
        graph_width = 330
        graph_height = 80
        graph_x = 25
        graph_y = 100 + (self.num_agents * 25)
        
        pygame.draw.rect(self.window, (15, 15, 20), (graph_x, graph_y, graph_width, graph_height))
        pygame.draw.rect(self.window, (100, 100, 100), (graph_x, graph_y, graph_width, graph_height), 1)
        
        title = self.font_small.render("ALTITUDE HISTORY (Z)", True, (150, 150, 150))
        self.window.blit(title, (graph_x + 5, graph_y + 5))

        max_alt = 10.0 
        for i in range(self.num_agents):
            hist = self.drones[i]['alt_history']
            if len(hist) > 1:
                points = []
                for j, alt in enumerate(hist):
                    px = graph_x + int((j / self.max_history) * graph_width)
                    py = graph_y + graph_height - int(min(alt / max_alt, 1.0) * (graph_height - 10))
                    points.append((px, py))
                pygame.draw.lines(self.window, COLOR_DRONE, False, points, 2)
                pygame.draw.circle(self.window, COLOR_DRONE, points[-1], 4)

    def render(self):
        if self.window is None:
            pygame.init()
            pygame.display.set_caption("Clean Tactical Environment (Multi-Agent & Multi-Box)")
            self.window = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("Consolas", 16, bold=True)
            self.font_small = pygame.font.SysFont("Consolas", 12, bold=True)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        self.handle_camera()
        
        for y in range(SCREEN_HEIGHT):
            blend = y / SCREEN_HEIGHT
            r = int(COLOR_SKY_TOP[0] + (COLOR_SKY_BOT[0] - COLOR_SKY_TOP[0]) * blend)
            g = int(COLOR_SKY_TOP[1] + (COLOR_SKY_BOT[1] - COLOR_SKY_TOP[1]) * blend)
            b = int(COLOR_SKY_TOP[2] + (COLOR_SKY_BOT[2] - COLOR_SKY_TOP[2]) * blend)
            pygame.draw.line(self.window, (r, g, b), (0, y), (SCREEN_WIDTH, y))

        draw_queue = []

        corners = [
            self.project_3d(-2, -2, 0), self.project_3d(self.grid_size+2, -2, 0),
            self.project_3d(self.grid_size+2, self.grid_size+2, 0), self.project_3d(-2, self.grid_size+2, 0)
        ]
        pygame.draw.polygon(self.window, COLOR_GRASS, [(c[0], c[1]) for c in corners])

        for i in range(self.grid_size + 1):
            sx1, sy1, d1 = self.project_3d(i, 0, 0)
            sx2, sy2, d2 = self.project_3d(i, self.grid_size, 0)
            draw_queue.append({'type': 'line', 'p1': (sx1, sy1), 'p2': (sx2, sy2), 'depth': (d1+d2)/2})
            sx1, sy1, d1 = self.project_3d(0, i, 0)
            sx2, sy2, d2 = self.project_3d(self.grid_size, i, 0)
            draw_queue.append({'type': 'line', 'p1': (sx1, sy1), 'p2': (sx2, sy2), 'depth': (d1+d2)/2})

        # Draw Shadows
        for i in range(self.num_agents):
            d = self.drones[i]
            self.draw_shadow(self.window, d['pos'][0], d['pos'][1], radius=25, alpha=150)
            
        for box in self.boxes:
            if box['status'] != 2: # Don't draw delivered boxes
                self.draw_shadow(self.window, box['pos'][0], box['pos'][1], radius=15, alpha=100)

        for t in self.trees: self.draw_shadow(self.window, t.pos[0], t.pos[1], radius=int(t.radius * self.scale * 1.5), alpha=120)
        for b in self.birds: self.draw_shadow(self.window, b.pos[0], b.pos[1], radius=12, alpha=80)
        for dog in self.dogs: self.draw_shadow(self.window, dog.pos[0], dog.pos[1], radius=10, alpha=90)

        # Queue Targets
        for box in self.boxes:
            if box['status'] != 2:
                tx, ty, td = self.project_3d(box['target_pos'][0], box['target_pos'][1], 0.05)
                draw_queue.append({'type': 'target', 'pos': (tx, ty), 'depth': td, 'status': box['status']})

        # Queue Environment
        for t in self.trees:
            bx, by, bd = self.project_3d(t.pos[0], t.pos[1], 0)
            tx_top, ty_top, _ = self.project_3d(t.pos[0], t.pos[1], t.height * 0.6) 
            draw_queue.append({'type': 'trunk', 'p1': (bx, by), 'p2': (tx_top, ty_top), 'width': int(t.radius * self.scale), 'depth': bd})
            cx, cy, cd = self.project_3d(t.pos[0], t.pos[1], t.height * 0.75)
            draw_queue.append({'type': 'leaves', 'pos': (cx, cy), 'radius': int(t.radius * 2.2 * self.scale), 'depth': cd})

        for b in self.birds:
            bx, by, bd = self.project_3d(b.pos[0], b.pos[1], b.pos[2])
            draw_queue.append({'type': 'bird', 'pos': (bx, by), 'depth': bd})
            
        for dog in self.dogs:
            dx, dy, dd = self.project_3d(dog.pos[0], dog.pos[1], dog.pos[2])
            draw_queue.append({'type': 'dog', 'pos': (dx, dy), 'depth': dd})

        # Queue Boxes & Drones
        for box in self.boxes:
            if box['status'] == 0: # Only draw standalone idle boxes (carried boxes render attached to drone)
                px, py, pd = self.project_3d(box['pos'][0], box['pos'][1], box['pos'][2])
                draw_queue.append({'type': 'box', 'pos': (px, py), 'depth': pd})

        for i in range(self.num_agents):
            d = self.drones[i]
            dx, dy, dd = self.project_3d(d['pos'][0], d['pos'][1], d['pos'][2])
            lx, ly, _ = self.project_3d(d['pos'][0], d['pos'][1], 0)
            draw_queue.append({'type': 'laser', 'p1': (dx, dy), 'p2': (lx, ly), 'depth': dd + 0.1})
            draw_queue.append({
                'type': 'drone', 'pos': (dx, dy), 'depth': dd, 
                'rotor_angle': d['rotor_angle'], 
                'carrying_package': (d['carrying_box'] is not None)
            })

        draw_queue.sort(key=lambda item: item['depth'], reverse=True)

        for item in draw_queue:
            if item['type'] == 'line':
                pygame.draw.line(self.window, COLOR_GRID, item['p1'], item['p2'], 1)
            elif item['type'] == 'target':
                col = COLOR_DROP if item['status'] == 0 else (0, 255, 0) # Green if en-route
                pygame.draw.circle(self.window, col, item['pos'], 22, 4)
                pygame.draw.line(self.window, col, (item['pos'][0]-15, item['pos'][1]-15), (item['pos'][0]+15, item['pos'][1]+15), 5)
                pygame.draw.line(self.window, col, (item['pos'][0]+15, item['pos'][1]-15), (item['pos'][0]-15, item['pos'][1]+15), 5)
            elif item['type'] == 'trunk':
                pygame.draw.line(self.window, COLOR_TRUNK, item['p1'], item['p2'], item['width'])
            elif item['type'] == 'leaves':
                pygame.draw.circle(self.window, COLOR_LEAVES, item['pos'], item['radius'])
                pygame.draw.circle(self.window, COLOR_LEAVES_OUTLINE, item['pos'], item['radius'], 2) 
            elif item['type'] == 'bird':
                pygame.draw.circle(self.window, (50,50,50), item['pos'], 8)
                pygame.draw.line(self.window, (220,220,220), (item['pos'][0]-10, item['pos'][1]-5), item['pos'], 3)
                pygame.draw.line(self.window, (220,220,220), (item['pos'][0]+10, item['pos'][1]-5), item['pos'], 3)
            elif item['type'] == 'dog':
                pygame.draw.circle(self.window, COLOR_DOG, item['pos'], 10)
                pygame.draw.polygon(self.window, (100, 50, 20), [
                    (item['pos'][0]-8, item['pos'][1]-10), (item['pos'][0]-2, item['pos'][1]-6), (item['pos'][0]-10, item['pos'][1]-2)
                ])
                pygame.draw.polygon(self.window, (100, 50, 20), [
                    (item['pos'][0]+8, item['pos'][1]-10), (item['pos'][0]+2, item['pos'][1]-6), (item['pos'][0]+10, item['pos'][1]-2)
                ])
            elif item['type'] == 'box':
                rect = pygame.Rect(item['pos'][0]-12, item['pos'][1]-12, 24, 24)
                pygame.draw.rect(self.window, COLOR_BOX, rect)
                pygame.draw.rect(self.window, (0,0,0), rect, 2) 
            elif item['type'] == 'laser':
                x1, y1, x2, y2 = item['p1'][0], item['p1'][1], item['p2'][0], item['p2'][1]
                dist = max(1, math.hypot(x2 - x1, y2 - y1))
                dashes = int(dist / 12)
                for i in range(dashes):
                    if i % 2 == 0:
                        start = (x1 + (x2-x1)*i/dashes, y1 + (y2-y1)*i/dashes)
                        end = (x1 + (x2-x1)*(i+1)/dashes, y1 + (y2-y1)*(i+1)/dashes)
                        pygame.draw.line(self.window, COLOR_LASER, start, end, 2)
            elif item['type'] == 'drone':
                pygame.draw.ellipse(self.window, COLOR_DRONE, (item['pos'][0]-18, item['pos'][1]-12, 36, 24))
                pygame.draw.circle(self.window, (255, 255, 255), item['pos'], 8)
                
                for angle_offset in [0, 90, 180, 270]:
                    rad = math.radians(item['rotor_angle'] + angle_offset)
                    rx = item['pos'][0] + math.cos(rad) * 20
                    ry = item['pos'][1] + math.sin(rad) * 8
                    pygame.draw.line(self.window, COLOR_DRONE_ROTOR, item['pos'], (rx, ry), 3)

                if item['carrying_package']:
                    pygame.draw.rect(self.window, COLOR_BOX, (item['pos'][0]-10, item['pos'][1]+8, 20, 20))
                    pygame.draw.rect(self.window, (0,0,0), (item['pos'][0]-10, item['pos'][1]+8, 20, 20), 2)

        # UI Overlay 
        ui_height = 100 + (self.num_agents * 25)
        ui_bg = pygame.Surface((410, ui_height)) 
        ui_bg.set_alpha(220)
        ui_bg.fill((20, 20, 25))
        self.window.blit(ui_bg, (15, 15))

        delivered_count = sum(1 for b in self.boxes if b['status'] == 2)
        
        ui_texts = [
            f"MULTI-AGENT LOGISTICS: {self.num_agents} Drones, {self.num_boxes} Boxes",
            f"PROGRESS: {delivered_count}/{self.num_boxes} Delivered | STEP: {self.steps}"
        ]
        for i in range(self.num_agents):
            d = self.drones[i]
            ui_texts.append(f"A{i} REW:{d['total_reward']:>5.1f} | Z:{d['pos'][2]:>4.1f} | {d['status'][:15]}")
        
        for i, text in enumerate(ui_texts):
            color = COLOR_TEXT
            if "SUCCESS" in text: color = (50, 255, 50)
            elif "CRASH" in text or "STRIKE" in text: color = (255, 80, 80)
            
            img = self.font.render(text, True, color)
            self.window.blit(img, (25, 25 + (i * 25)))

        self.draw_live_graph()

        pygame.display.flip()
        self.clock.tick(FPS)


if __name__ == "__main__":
    # NEW: Toggle num_agents and num_boxes parameters
    env = BirdsEyeDroneEnv(num_agents=10, num_boxes=10, grid_size=12, num_trees=6, num_birds=0, num_dogs=0, random_layout=False, moving_birds=False, moving_dogs=False)
    
    print(f"Starting Multi-Agent Simulation with {env.num_agents} drones and {env.num_boxes} boxes...")
    while True:
        obs, _ = env.reset()
        done = False
        while not done:
            action_dict = {i: env.action_space[i].sample() for i in range(env.num_agents)} 
            
            obs_dict, reward_dict, done_dict, _, info = env.step(action_dict)
            done = done_dict["__all__"]
            env.render()
            time.sleep(0.05)