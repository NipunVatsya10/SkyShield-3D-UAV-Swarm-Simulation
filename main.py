from environment.uav_env import UAVEnvironment
import random
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

plt.ion()

grid_size = 10
num_drones = 3
env = UAVEnvironment(grid_size=grid_size, num_drones=num_drones, num_obstacles=8)

fig = plt.figure(figsize=(9,7))
ax = fig.add_subplot(111, projection='3d')

state = env.reset()
trails = [[] for _ in range(num_drones)]

# -------- Create Terrain Heightmap --------
X = np.linspace(0, grid_size-1, grid_size)
Y = np.linspace(0, grid_size-1, grid_size)
X, Y = np.meshgrid(X, Y)

# Smooth hill terrain
Z_terrain = 0.5 * np.sin(X/2) + 0.5 * np.cos(Y/2)

def draw_scene(positions, step):

    ax.clear()

    # -------- Terrain Surface --------
    ax.plot_surface(X, Y, Z_terrain,cmap='terrain',alpha=0.9,
        edgecolor='none',
        antialiased=True)


    # -------- Obstacles --------
    for obs in env.obstacles:
        ox, oy, oh = obs
        ground_height = Z_terrain[int(oy)][int(ox)]
        ax.bar3d(ox, oy, ground_height,
                 1, 1, oh,
                 color='darkgreen',
                 alpha=0.8)

    # -------- Drones --------
    for i, drone in enumerate(positions):
        x, y, z = drone

        # Trail
        trails[i].append([x, y, z])
        trail_x = [p[0] for p in trails[i]]
        trail_y = [p[1] for p in trails[i]]
        trail_z = [p[2] for p in trails[i]]
        ax.plot(trail_x, trail_y, trail_z, linestyle="--")

        # Drone body
        ax.scatter(x, y, z, c='blue', s=80)

        # Radar Cone (Visible)
        theta = np.linspace(0, 2*np.pi, 30)
        r = 1.5
        cone_x = x + r*np.cos(theta)
        cone_y = y + r*np.sin(theta)
        cone_z = np.full_like(theta, Z_terrain[int(y)][int(x)])

        ax.plot(cone_x, cone_y, cone_z, color='cyan', alpha=0.6)


    # -------- Camera Rotation --------
    ax.view_init(elev=35, azim=step * 3)

    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_zlim(0, 8)

    ax.set_title(f"SkyShield 3D UAV Swarm Simulation | Step {step}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Altitude")

    plt.draw()


# -------- Main Loop --------
for step in range(40):

    actions = [random.randint(0,5) for _ in range(num_drones)]

    old_state = state.copy()
    new_state, rewards = env.step(actions)

    # -------- Smooth 3D Interpolation --------
    frames = 8
    for f in range(1, frames+1):

        interpolated_positions = []

        for i in range(num_drones):
            x0, y0, z0 = old_state[i]
            x1, y1, z1 = new_state[i]

            x = x0 + (x1 - x0) * f/frames
            y = y0 + (y1 - y0) * f/frames
            z = z0 + (z1 - z0) * f/frames

            interpolated_positions.append([x, y, z])

        draw_scene(interpolated_positions, step)
        plt.pause(0.05)

    state = new_state

plt.ioff()
plt.show()
