import gymnasium as gym
import numpy as np
import random

env = gym.make('FrozenLake-v1', desc=None, map_name="4x4", is_slippery=False, render_mode=None)

state_size = env.observation_space.n
action_size = env.action_space.n
q_table = np.zeros((state_size, action_size))

learning_rate = 0.8
discount_factor = 0.95

epsilon = 1.0           # Exploration rate

epsilon_decay = 0.001
min_epsilon = 0.01
train_episodes = 1000

for episode in range(train_episodes):
    state, info = env.reset()
    terminated = False
    truncated = False

    while not (terminated or truncated):
        
        if random.uniform(0, 1) < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state, :]) 

        next_state, reward, terminated, truncated, info = env.step(action)

        q_table[state, action] = q_table[state, action] + learning_rate * (
            reward + discount_factor * np.max(q_table[next_state, :]) - q_table[state, action]
        )

        state = next_state

    epsilon = max(min_epsilon, epsilon - epsilon_decay)

print("Training finished.\n")
print("Learned Q-Table:")
print(q_table)

env = gym.make('FrozenLake-v1', desc=None, map_name="4x4", is_slippery=False, render_mode="human")

for episode in range(train_episodes):
    state, info = env.reset()
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = np.argmax(q_table[state, :]) 

        next_state, reward, terminated, truncated, info = env.step(action)

        state = next_state

env.close()