import random
import numpy as np

from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim

# DQN NETWORK

class DQN(nn.Module):

    def __init__(self,state_size,action_size):
        super(DQN, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_size)
        )

    def forward(self, x):
        return self.fc(x)

# DQN AGENT

class DQNAgent:

    def __init__(self,state_size,action_size):
        self.state_size = state_size
        self.action_size = action_size

        # EXPERIENCE REPLAY

        self.memory = deque(maxlen=5000)

        # HYPERPARAMETERS

        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001

        # MAIN NETWORK

        self.model = DQN(
            state_size,
            action_size
        )

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate
        )

        self.criterion = nn.MSELoss()

    # STORE EXPERIENCE

    def remember(self,state,action,reward,next_state,done):

        self.memory.append(
            (
                state,
                action,
                reward,
                next_state,
                done
            )
        )

    # ACTION SELECTION

    def act(self, state):

        if np.random.rand() <= self.epsilon:

            return random.randrange(self.action_size)

        state_tensor = torch.FloatTensor(state)
        q_values = self.model(state_tensor)

        return torch.argmax(q_values).item()

    # TRAINING

    def replay(self, batch_size):

        if len(self.memory) < batch_size:
            return

        minibatch = random.sample(
            self.memory,
            batch_size
        )

        for (state,action,reward,next_state,done) in minibatch:

            state_tensor = torch.FloatTensor(state)
            next_state_tensor = torch.FloatTensor(next_state)

            target = reward

            if not done:

                target += (
                    self.gamma *
                    torch.max(
                        self.model(
                            next_state_tensor
                        )
                    ).item()
                )

            target_f = self.model(state_tensor)

            target_f[action] = target

            output = self.model(state_tensor)

            loss = self.criterion(
                output,
                target_f.detach()
            )

            self.optimizer.zero_grad()

            loss.backward()

            self.optimizer.step()

        # EPSILON DECAY

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay