import numpy as np
import pandas as pd

def generate_data(n=2000):
    pressure = 100 + np.random.normal(0, 1, n)
    flow = 50 + np.random.normal(0, 1, n)

    leak_start = np.random.randint(800, 1200)

    #pressure[leak_start:] -= np.linspace(0, 40, n - leak_start)
    #flow[leak_start:] -= np.linspace(0, 25, n - leak_start)

    # Leak severity
    leak_size = np.random.uniform(0.1, 1.0)

    # Pressure drop based on severity
    pressure[leak_start:] -= np.linspace(
        0,
        40 * leak_size,
        n - leak_start
    )

    # Flow drop based on severity
    flow[leak_start:] -= np.linspace(
        0,
        25 * leak_size,
        n - leak_start
    )

    severity = np.zeros(n)

    severity[leak_start:] = leak_size

    #leak = np.zeros(n)
    #leak[leak_start:] = 1

    leak_section = np.zeros(n)

    section = np.random.choice([1, 2, 3])

    leak_section[leak_start:] = section

    df = pd.DataFrame({
        "pressure": pressure,
        "flow": flow,
        "leak": leak_section,
        "severity": severity
    })

    return df