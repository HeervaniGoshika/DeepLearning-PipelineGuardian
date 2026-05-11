import numpy as np

class DigitalTwin:

    def __init__(self):

        self.sections = {
            "A": {
                "pressure": 100,
                "flow": 50
            },

            "B": {
                "pressure": 95,
                "flow": 48
            },

            "C": {
                "pressure": 90,
                "flow": 45
            }
        }

        self.leak_section = None

        self.leak_size = 0

    def create_leak(self):

        self.leak_section = np.random.choice(
            ["A", "B", "C"]
        )

        self.leak_size = np.random.uniform(
            0.1,
            1.0
        )

    def update(self):

        if self.leak_section:

            self.sections[self.leak_section]["pressure"] -= (
                10 * self.leak_size
            )

            self.sections[self.leak_section]["flow"] -= (
                6 * self.leak_size
            )

        return self.sections