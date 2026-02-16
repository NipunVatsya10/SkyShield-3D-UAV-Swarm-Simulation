import numpy as np
import random


class UAVEnvironment:
    def __init__(self, grid_size=10, num_drones=3, num_obstacles=8):
        self.grid_size = grid_size
        self.num_drones = num_drones
        self.num_obstacles = num_obstacles
        self.reset()

    def reset(self):

        # Reset environment state
        self.drone_positions = []
        self.covered = np.zeros((self.grid_size, self.grid_size))
        self.obstacles = []
        self.battery = [100 for _ in range(self.num_drones)]

        # Create 3D obstacles (x, y, height)
        for _ in range(self.num_obstacles):
            x = random.randint(0, self.grid_size - 1)
            y = random.randint(0, self.grid_size - 1)
            height = random.randint(2, 4)  # obstacle height
            self.obstacles.append([x, y, height])

        # Initialize drones safely
        for _ in range(self.num_drones):

            attempts = 0

            while attempts < 50:
                x = random.randint(0, self.grid_size - 1)
                y = random.randint(0, self.grid_size - 1)
                z = random.randint(2, 4)  # start above ground

                # Ensure drone not inside obstacle
                collision = False
                for obs in self.obstacles:
                    ox, oy, oh = obs
                    if x == ox and y == oy and z <= oh:
                        collision = True
                        break

                if not collision:
                    self.drone_positions.append([x, y, z])
                    break

                attempts += 1

        return self.drone_positions

    def step(self, actions):

        rewards = []

        for i, action in enumerate(actions):

            x, y, z = self.drone_positions[i]

            # -------- 3D Movement --------
            if action == 0 and y < self.grid_size - 1:
                y += 1
            elif action == 1 and y > 0:
                y -= 1
            elif action == 2 and x > 0:
                x -= 1
            elif action == 3 and x < self.grid_size - 1:
                x += 1
            elif action == 4 and z < 6:  # Ascend
                z += 1
            elif action == 5 and z > 1:  # Descend
                z -= 1

            # Update drone position
            self.drone_positions[i] = [x, y, z]

            # Reduce battery
            self.battery[i] -= 1

            # -------- 3D Obstacle Collision --------
            collision = False
            for obs in self.obstacles:
                ox, oy, oh = obs
                if x == ox and y == oy and z <= oh:
                    collision = True
                    break

            if collision:
                rewards.append(-5)
                continue

            # -------- Ground Coverage Logic --------
            if self.covered[x][y] == 0:
                self.covered[x][y] = 1
                rewards.append(1)
            else:
                rewards.append(0)

        # -------- Drone-to-Drone Collision (3D) --------
        unique_positions = set(tuple(pos) for pos in self.drone_positions)
        if len(unique_positions) != len(self.drone_positions):
            rewards = [r - 5 for r in rewards]

        return self.drone_positions, rewards
