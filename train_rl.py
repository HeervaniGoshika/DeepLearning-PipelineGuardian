from environment.pipeline_env import PipelineEnv
from models.dqn_agent import DQNAgent

import numpy as np
import torch

# INITIALIZE ENVIRONMENT

env = PipelineEnv()

state_size = env.observation_space.shape[0]

action_size = env.action_space.n

# INITIALIZE AGENT

agent = DQNAgent(state_size,action_size)

# TRAINING PARAMETERS

episodes = 1000

batch_size = 32

# TRAINING LOOP

for episode in range(episodes):

    state = env.reset()

    total_reward = 0

    done = False

    while not done:

        # AGENT CHOOSES ACTION

        action = agent.act(state)

        # ENVIRONMENT RESPONDS

        next_state, reward, done, info = env.step(action)

        # STORE EXPERIENCE

        agent.remember(
            state,
            action,
            reward,
            next_state,
            done
        )

        # MOVE TO NEXT STATE

        state = next_state

        total_reward += reward

        # TRAIN DQN

        agent.replay(batch_size)

    # EPISODE LOGGING

    print(
        f"Episode: {episode + 1}/{episodes}"
    )

    print(
        f"Total Reward: {total_reward:.2f}"
    )

    print(
        f"Epsilon: {agent.epsilon:.4f}"
    )

    print("-" * 50)

print("✅ RL Training Completed!")


torch.save(
    agent.model.state_dict(),
    "models_saved/dqn_model.pth"
)

print("✅ DQN model saved!")