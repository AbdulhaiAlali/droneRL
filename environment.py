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
COLOR_DOG = (139, 69, 19)        # NEW: Brown color for dogs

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

# NEW: Dog class with jumping physics
class Dog:
    def __init__(self, pos=None, vel=None, grid_size=GRID_SIZE):
        self.grid_size = grid_size
        if pos is not None:
            self.pos = np.array(pos, dtype=float)
            self.vel = np.array(vel, dtype=float)
        else:
            # Start on the ground (Z=0)
            self.pos = np.array([random.uniform(1, grid_size-1), random.uniform(1, grid_size-1), 0.0])
            self.vel = np.random.uniform(-0.15, 0.15, size=3)
            # Give an initial jump velocity
            self.vel[2] = random.uniform(0.4, 0.8) 

    def move(self):
        # Move X/Y
        self.pos[:2] += self.vel[:2]
        for i in range(2):
            if self.pos[i] <= 0 or self.pos[i] >= self.grid_size:
                self.vel[i] *= -1
                self.pos[i] = np.clip(self.pos[i], 0, self.grid_size)
        
        # Move Z (Jumping Physics)
        self.pos[2] += self.vel[2]
        self.vel[2] -= 0.08  # Gravity effect
        
        # Hit the ground: bounce/jump again
        if self.pos[2] <= 0:
            self.pos[2] = 0
            self.vel[2] = random.uniform(0.5, 0.9)  # New random jump strength

class BirdsEyeDroneEnv(gym.Env):
    # NEW: added num_dogs and moving_dogs parameters
    def __init__(self, grid_size=GRID_SIZE, num_trees=6, num_birds=3, num_dogs=2, random_layout=True, moving_birds=True, moving_dogs=True):
        super().__init__()
        self.grid_size = grid_size
        self.num_trees = num_trees
        self.num_birds = num_birds
        self.num_dogs = num_dogs
        self.random_layout = random_layout 
        self.moving_birds = moving_birds
        self.moving_dogs = moving_dogs 
        
        self.action_space = spaces.Discrete(7)
        # NEW: Added dog dimensions to observation space so the agent can learn to avoid them
        obs_dim = 3 + 3 + 3 + 3 + (3 * self.num_trees) + (3 * self.num_dogs) + 1
        self.observation_space = spaces.Box(low=-100, high=100, shape=(obs_dim,), dtype=np.float32)

        self.window = None
        self.clock = None
        
        # Camera Settings
        self.cam_yaw = math.radians(-20)   
        self.cam_pitch = math.radians(70) 
        self.scale = 45                    
        self.offset_x = SCREEN_WIDTH // 2
        self.offset_y = SCREEN_HEIGHT // 2 + 100

        self.reset()

    def reset(self, seed=None):
        super().reset(seed=seed)
        
        if self.random_layout:
            self.drone_pos = np.array([random.uniform(2, self.grid_size-2), random.uniform(2, self.grid_size-2), 9.0])
            self.package_pos = np.array([random.randint(1, self.grid_size-2), random.randint(1, self.grid_size-2), 0.0])
            self.target_pos = np.array([random.randint(1, self.grid_size-2), random.randint(1, self.grid_size-2), 0.0])
            while np.linalg.norm(self.target_pos - self.package_pos) < 4:
                self.target_pos = np.array([random.randint(1, self.grid_size-2), random.randint(1, self.grid_size-2), 0.0])
            
            self.trees = [Tree(grid_size=self.grid_size) for _ in range(self.num_trees)]
            self.birds = [Bird(grid_size=self.grid_size) for _ in range(self.num_birds)]
            self.dogs = [Dog(grid_size=self.grid_size) for _ in range(self.num_dogs)] # NEW
        else:
                    self.drone_pos = np.array([2.0, 2.0, 9.0])
                    self.package_pos = np.array([3.0, 3.0, 0.0])
                    self.target_pos = np.array([9.0, 9.0, 0.0])
                    
                    # --- Fixed Trees ---
                    fixed_trees_data = [
                        {'pos': [4.0, 5.0], 'h': 6.0, 'r': 0.6}, {'pos': [7.0, 3.0], 'h': 5.0, 'r': 0.5},
                        {'pos': [6.0, 8.0], 'h': 7.0, 'r': 0.7}, {'pos': [2.0, 8.0], 'h': 4.5, 'r': 0.4},
                        {'pos': [8.0, 6.0], 'h': 5.5, 'r': 0.6}, {'pos': [5.0, 2.0], 'h': 4.0, 'r': 0.5}
                    ]
                    self.trees = [Tree(pos=t['pos'], height=t['h'], radius=t['r']) for t in fixed_trees_data[:self.num_trees]]
                    while len(self.trees) < self.num_trees:
                        self.trees.append(Tree(grid_size=self.grid_size))
                    
                    # --- Fixed Birds ---
                    fixed_birds_data = [
                        {'pos': [5.0, 5.0, 6.0], 'vel': [0.1, -0.1, 0.0]}, {'pos': [8.0, 2.0, 5.0], 'vel': [-0.1, 0.15, 0.0]},
                        {'pos': [2.0, 7.0, 7.0], 'vel': [0.15, 0.05, 0.0]}
                    ]
                    self.birds = [Bird(pos=b['pos'], vel=b['vel']) for b in fixed_birds_data[:self.num_birds]]
                    # If you ask for more birds than the fixed list has, spawn the rest randomly!
                    while len(self.birds) < self.num_birds:
                        self.birds.append(Bird(grid_size=self.grid_size))
                    
                    # --- Fixed Dogs ---
                    fixed_dogs_data = [
                        {'pos': [3.0, 6.0, 0.0], 'vel': [0.1, 0.1, 0.6]}, {'pos': [7.0, 7.0, 0.0], 'vel': [-0.1, -0.05, 0.4]}
                    ]
                    self.dogs = [Dog(pos=d['pos'], vel=d['vel']) for d in fixed_dogs_data[:self.num_dogs]]
                    # If you ask for more dogs than the fixed list has, spawn the rest randomly!
                    while len(self.dogs) < self.num_dogs:
                        self.dogs.append(Dog(grid_size=self.grid_size))

        self.drone_vel = np.zeros(3)
        self.carrying_package = False
        self.done = False
        self.steps = 0
        self.total_reward = 0
        self.status = "NAVIGATING"
        self.rotor_angle = 0
        
        self.alt_history = [self.drone_pos[2]]
        self.max_history = 100 
        
        return self._get_obs(), {}

    def _get_obs(self):
        tree_data = np.concatenate([[t.pos[0], t.pos[1], t.height] for t in self.trees]).flatten()
        # NEW: Added dog data to observations so the agent can learn to avoid the jumping dogs
        dog_data = np.concatenate([[d.pos[0], d.pos[1], d.pos[2]] for d in self.dogs]).flatten() if self.num_dogs > 0 else np.array([])
        
        return np.concatenate((
            self.drone_pos, self.drone_vel, self.package_pos, self.target_pos,
            tree_data, dog_data, [1.0 if self.carrying_package else 0.0]
        )).astype(np.float32)

    def step(self, action):
            self.steps += 1
            self.rotor_angle = (self.rotor_angle + 30) % 360 
            
            # Base time penalty (encourages speed)
            reward = -0.5 
            
            # --- 1. PRE-MOVE DISTANCE CALCULATION ---
            if not self.carrying_package:
                # Phase 1: Distance to Package
                old_dist = np.linalg.norm(self.drone_pos[:2] - self.package_pos[:2]) + abs(self.drone_pos[2] - self.package_pos[2])
            else:
                # Phase 2: Distance to Target Drop-off location
                old_dist = np.linalg.norm(self.drone_pos[:2] - self.target_pos[:2]) + abs(self.drone_pos[2] - self.target_pos[2])

            # --- 2. APPLY PHYSICS ---
            accel = np.zeros(3)
            if action == 0: accel[0] += 0.4 
            elif action == 1: accel[0] -= 0.4 
            elif action == 2: accel[1] += 0.4 
            elif action == 3: accel[1] -= 0.4 
            elif action == 4: accel[2] += 0.4 
            elif action == 5: accel[2] -= 0.4 
            
            self.drone_vel += accel
            self.drone_vel *= 0.85 # Drag
            self.drone_pos += self.drone_vel

            # Floor constraint
            if self.drone_pos[2] <= 0:
                self.drone_pos[2] = 0
                self.drone_vel[2] = 0

            # Lethal Boundaries (No safe corners)
            if (np.any(self.drone_pos[:2] <= 0) or 
                np.any(self.drone_pos[:2] >= self.grid_size) or 
                self.drone_pos[2] > 12): # Ceiling
                self.status = "BOUNDARY CRASH!"
                return self._get_obs(), -100, True, False, {}

            # --- 3. POST-MOVE DISTANCE & REWARD SHAPING ---
            if not self.carrying_package:
                new_dist = np.linalg.norm(self.drone_pos[:2] - self.package_pos[:2]) + abs(self.drone_pos[2] - self.package_pos[2])
                reward += (old_dist - new_dist) * 3.0
            else:
                new_dist = np.linalg.norm(self.drone_pos[:2] - self.target_pos[:2]) + abs(self.drone_pos[2] - self.target_pos[2])
                reward += (old_dist - new_dist) * 5.0

            # --- 4. UPDATE GRAPH & MOVE OBSTACLES ---
            self.alt_history.append(self.drone_pos[2])
            if len(self.alt_history) > self.max_history:
                self.alt_history.pop(0)

            if self.moving_birds:
                for b in self.birds: b.move()
            
            # NEW: Move dogs
            if self.moving_dogs:
                for d in self.dogs: d.move()

            # --- 5. COLLISIONS ---
            for t in self.trees:
                if np.linalg.norm(self.drone_pos[:2] - t.pos) < (t.radius + 0.3) and self.drone_pos[2] < t.height:
                    self.status = "TREE CRASH!"
                    return self._get_obs(), -100, True, False, {}

            for b in self.birds:
                if np.linalg.norm(self.drone_pos - b.pos) < 0.8:
                    self.status = "BIRD STRIKE!"
                    return self._get_obs(), -100, True, False, {}
            
            # NEW: Dog collisions
            for d in self.dogs:
                if np.linalg.norm(self.drone_pos - d.pos) < 0.8:
                    self.status = "DOG STRIKE!"
                    return self._get_obs(), -100, True, False, {}

            # --- 6. LOGISTICS (PICKUP AND DROPOFF) ---
            if not self.carrying_package:
                if np.linalg.norm(self.drone_pos[:2] - self.package_pos[:2]) < 0.8 and self.drone_pos[2] < 0.5:
                    self.carrying_package = True
                    self.status = "PACKAGE SECURED"
                    reward += 50
            else:
                self.package_pos = self.drone_pos.copy()
                self.package_pos[2] -= 0.5 
                
                if np.linalg.norm(self.drone_pos[:2] - self.target_pos[:2]) < 0.8 and self.drone_pos[2] < 0.5:
                    self.status = "DELIVERY SUCCESS!"
                    return self._get_obs(), 100, True, False, {}

            self.total_reward += reward
            return self._get_obs(), reward, self.done, False, {}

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
        graph_y = 180
        
        pygame.draw.rect(self.window, (15, 15, 20), (graph_x, graph_y, graph_width, graph_height))
        pygame.draw.rect(self.window, (100, 100, 100), (graph_x, graph_y, graph_width, graph_height), 1)
        
        title = self.font_small.render("ALTITUDE HISTORY (Z)", True, (150, 150, 150))
        self.window.blit(title, (graph_x + 5, graph_y + 5))

        if len(self.alt_history) > 1:
            points = []
            max_alt = 10.0 
            for i, alt in enumerate(self.alt_history):
                px = graph_x + int((i / self.max_history) * graph_width)
                py = graph_y + graph_height - int(min(alt / max_alt, 1.0) * (graph_height - 10))
                points.append((px, py))
            pygame.draw.lines(self.window, COLOR_DRONE, False, points, 2)
            pygame.draw.circle(self.window, COLOR_DRONE, points[-1], 4)

    def render(self):
        if self.window is None:
            pygame.init()
            pygame.display.set_caption("Clean Tactical Environment")
            self.window = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("Consolas", 18, bold=True)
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

        self.draw_shadow(self.window, self.drone_pos[0], self.drone_pos[1], radius=25, alpha=150)
        if not self.carrying_package:
            self.draw_shadow(self.window, self.package_pos[0], self.package_pos[1], radius=15, alpha=100)
        
        for t in self.trees:
            self.draw_shadow(self.window, t.pos[0], t.pos[1], radius=int(t.radius * self.scale * 1.5), alpha=120)
        for b in self.birds:
            self.draw_shadow(self.window, b.pos[0], b.pos[1], radius=12, alpha=80)
        
        # NEW: Draw dog shadows
        for d in self.dogs:
            self.draw_shadow(self.window, d.pos[0], d.pos[1], radius=10, alpha=90)

        tx, ty, td = self.project_3d(self.target_pos[0], self.target_pos[1], 0.05)
        draw_queue.append({'type': 'target', 'pos': (tx, ty), 'depth': td})

        # --- CLEAN SINGLE-CANOPY TREES ---
        for t in self.trees:
            bx, by, bd = self.project_3d(t.pos[0], t.pos[1], 0)
            tx_top, ty_top, _ = self.project_3d(t.pos[0], t.pos[1], t.height * 0.6) 
            draw_queue.append({'type': 'trunk', 'p1': (bx, by), 'p2': (tx_top, ty_top), 'width': int(t.radius * self.scale), 'depth': bd})
            
            # Single large canopy at the top
            cx, cy, cd = self.project_3d(t.pos[0], t.pos[1], t.height * 0.75)
            draw_queue.append({'type': 'leaves', 'pos': (cx, cy), 'radius': int(t.radius * 2.2 * self.scale), 'depth': cd})

        for b in self.birds:
            bx, by, bd = self.project_3d(b.pos[0], b.pos[1], b.pos[2])
            draw_queue.append({'type': 'bird', 'pos': (bx, by), 'depth': bd})
            
        # NEW: Queue dogs for rendering
        for d in self.dogs:
            dx, dy, dd = self.project_3d(d.pos[0], d.pos[1], d.pos[2])
            draw_queue.append({'type': 'dog', 'pos': (dx, dy), 'depth': dd})

        if not self.carrying_package:
            px, py, pd = self.project_3d(self.package_pos[0], self.package_pos[1], self.package_pos[2])
            draw_queue.append({'type': 'box', 'pos': (px, py), 'depth': pd})

        dx, dy, dd = self.project_3d(self.drone_pos[0], self.drone_pos[1], self.drone_pos[2])
        lx, ly, _ = self.project_3d(self.drone_pos[0], self.drone_pos[1], 0)
        draw_queue.append({'type': 'laser', 'p1': (dx, dy), 'p2': (lx, ly), 'depth': dd + 0.1})
        draw_queue.append({'type': 'drone', 'pos': (dx, dy), 'depth': dd})

        draw_queue.sort(key=lambda item: item['depth'], reverse=True)

        for item in draw_queue:
            if item['type'] == 'line':
                pygame.draw.line(self.window, COLOR_GRID, item['p1'], item['p2'], 1)
            elif item['type'] == 'target':
                pygame.draw.circle(self.window, COLOR_DROP, item['pos'], 22, 4)
                pygame.draw.line(self.window, COLOR_DROP, (item['pos'][0]-15, item['pos'][1]-15), (item['pos'][0]+15, item['pos'][1]+15), 5)
                pygame.draw.line(self.window, COLOR_DROP, (item['pos'][0]+15, item['pos'][1]-15), (item['pos'][0]-15, item['pos'][1]+15), 5)
            elif item['type'] == 'trunk':
                pygame.draw.line(self.window, COLOR_TRUNK, item['p1'], item['p2'], item['width'])
            elif item['type'] == 'leaves':
                pygame.draw.circle(self.window, COLOR_LEAVES, item['pos'], item['radius'])
                pygame.draw.circle(self.window, COLOR_LEAVES_OUTLINE, item['pos'], item['radius'], 2) 
            elif item['type'] == 'bird':
                pygame.draw.circle(self.window, (50,50,50), item['pos'], 8)
                pygame.draw.line(self.window, (220,220,220), (item['pos'][0]-10, item['pos'][1]-5), item['pos'], 3)
                pygame.draw.line(self.window, (220,220,220), (item['pos'][0]+10, item['pos'][1]-5), item['pos'], 3)
            # NEW: Render dogs
            elif item['type'] == 'dog':
                pygame.draw.circle(self.window, COLOR_DOG, item['pos'], 10)
                # Draw floppy ears to differentiate from birds
                pygame.draw.polygon(self.window, (100, 50, 20), [
                    (item['pos'][0]-8, item['pos'][1]-10),
                    (item['pos'][0]-2, item['pos'][1]-6),
                    (item['pos'][0]-10, item['pos'][1]-2)
                ])
                pygame.draw.polygon(self.window, (100, 50, 20), [
                    (item['pos'][0]+8, item['pos'][1]-10),
                    (item['pos'][0]+2, item['pos'][1]-6),
                    (item['pos'][0]+10, item['pos'][1]-2)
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
                    rad = math.radians(self.rotor_angle + angle_offset)
                    rx = item['pos'][0] + math.cos(rad) * 20
                    ry = item['pos'][1] + math.sin(rad) * 8
                    pygame.draw.line(self.window, COLOR_DRONE_ROTOR, item['pos'], (rx, ry), 3)

                if self.carrying_package:
                    pygame.draw.rect(self.window, COLOR_BOX, (item['pos'][0]-10, item['pos'][1]+8, 20, 20))
                    pygame.draw.rect(self.window, (0,0,0), (item['pos'][0]-10, item['pos'][1]+8, 20, 20), 2)

        # UI Overlay 
        ui_bg = pygame.Surface((410, 150)) # Widened slightly for extra text
        ui_bg.set_alpha(220)
        ui_bg.fill((20, 20, 25))
        self.window.blit(ui_bg, (15, 15))

        mode_text = "RANDOMIZED" if self.random_layout else "FIXED"
        bird_text = "MOVING" if self.moving_birds else "STATIC"
        dog_text = "MOVING" if self.moving_dogs else "STATIC" # NEW
        
        ui_texts = [
            f"LAYOUT: {mode_text} | B: {bird_text} | D: {dog_text}", # NEW
            f"STEP: {self.steps}  |  REW: {self.total_reward:.1f}",
            f"ALTITUDE (Z): {self.drone_pos[2]:.1f}",
            f"STATUS: {self.status}"
        ]
        
        for i, text in enumerate(ui_texts):
            color = (50, 255, 50) if "SUCCESS" in self.status else (255, 80, 80) if "CRASH" or "STRIKE" in self.status else COLOR_TEXT
            img = self.font.render(text, True, color)
            self.window.blit(img, (25, 25 + (i * 25)))

        self.draw_live_graph()

        pygame.display.flip()
        self.clock.tick(FPS)


if __name__ == "__main__":
    # NEW: Toggle moving_dogs and num_dogs HERE
    env = BirdsEyeDroneEnv(grid_size=12, num_trees=6, num_birds=5, num_dogs=5, random_layout=False, moving_birds=True, moving_dogs=True)
    
    print("Starting Clean Tactical Simulation...")
    while True:
        state, _ = env.reset()
        done = False
        while not done:
            action = np.random.randint(0, 7) 
            state, reward, done, _, info = env.step(action)
            env.render()
            time.sleep(0.05) # Reduced sleep so you can actually watch them jump smoothly