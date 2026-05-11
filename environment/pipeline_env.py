import gym
import numpy as np

from gym import spaces

class PipelineEnv(gym.Env):

    def __init__(self):

        super(PipelineEnv, self).__init__()

        # ACTIONS

        # 0 → Do Nothing
        # 1 → Reduce Pressure
        # 2 → Close Valve A
        # 3 → Close Valve B
        # 4 → Emergency Shutdown

        self.action_space = spaces.Discrete(5)

        # STATE SPACE

        # pressure
        # flow
        # leak probability
        # leak severity

        self.observation_space = spaces.Box(
            low=0,
            high=200,
            shape=(4,),
            dtype=np.float32
        )

        self.reset()

    # RESET ENVIRONMENT

    def reset(self):

        self.pressure = 100

        self.flow = 50

        self.leak_probability = np.random.uniform(
            0,
            0.2
        )

        self.leak_severity = np.random.uniform(
            0,
            0.3
        )

        self.timestep = 0

        return self._get_state()

    # GET STATE

    def _get_state(self):

        return np.array([
            self.pressure,
            self.flow,
            self.leak_probability,
            self.leak_severity
        ], dtype=np.float32)

    # STEP FUNCTION

    def step(self, action):

        self.timestep += 1

        # Leak worsens over time
        self.leak_probability += np.random.uniform(
            0.01,
            0.05
        )

        self.leak_severity += np.random.uniform(
            0.01,
            0.04
        )

        self.leak_probability = min(
            self.leak_probability,
            1.0
        )

        self.leak_severity = min(
            self.leak_severity,
            1.0
        )

        # PIPELINE DEGRADATION

        self.pressure -= (
            self.leak_severity * 3
        )

        self.flow -= (
            self.leak_severity * 2
        )

        # ACTION EFFECTS

        reward = 0

        if action == 0:
            # Do nothing
            #reward -= 10 * self.leak_severity
            reward -= (
                20 * self.leak_severity
            )

        elif action == 1:
            # Reduce pressure
            self.pressure -= 5

            #reward += 5
            reward += (
                10 - (5 * self.leak_severity)
            )

        elif action == 2:
            # Close valve A
            self.flow -= 10

            reward += 20
            #reward += (20 - (10 * self.leak_severity))

            if self.leak_severity < 0.2:
                reward -= 25

        elif action == 3:
            # Close valve B
            self.flow -= 10

            reward += 20
            #reward += (20 - (10 * self.leak_severity))
            if self.leak_severity < 0.2:
                reward -= 25

        elif action == 4:

            self.pressure = 0

            self.flow = 0

            # Heavy shutdown penalty

            reward -= 40

        # Only beneficial if leak severe

        if self.leak_severity > 0.8:

            reward += 60

        # LEAK LOSS PENALTY

        leak_loss = (
            self.leak_probability *
            self.leak_severity *
            100
        )

        reward -= leak_loss

        # TERMINATION

        done = False

        if (
            self.pressure <= 0
            or self.flow <= 0
            or self.timestep >= 100
        ):
            done = True

        next_state = self._get_state()

        info = {
            "leak_loss": leak_loss
        }

        return next_state, reward, done, info