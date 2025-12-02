import numpy as np
import pandas as pd

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

N_SAMPLES = 5000
N_FEATURES = 57

# Class labels
CLASSES = ["Normal", "DoS", "PortScan", "BruteForce"]
CLASS_PROBS = [0.50, 0.20, 0.15, 0.15]  # must sum to 1.0

# Assign classes
y_idx = np.random.choice(len(CLASSES), size=N_SAMPLES, p=CLASS_PROBS)
y = [CLASSES[i] for i in y_idx]

# Storage for features
X = np.zeros((N_SAMPLES, N_FEATURES), dtype=float)

for i in range(N_SAMPLES):
    c = CLASSES[y_idx[i]]

    # 40 continuous features
    if c == "Normal":
        cont = np.random.normal(loc=0.0, scale=1.0, size=40)
    elif c == "DoS":
        cont = np.random.normal(loc=1.5, scale=1.2, size=40)
    elif c == "PortScan":
        cont = np.random.normal(loc=0.5, scale=0.8, size=40)
    elif c == "BruteForce":
        cont = np.random.normal(loc=0.8, scale=1.0, size=40)
    else:
        cont = np.random.normal(loc=0.0, scale=1.0, size=40)

    # 10 discrete integer features
    if c == "Normal":
        disc = np.random.randint(low=0, high=6, size=10)
    elif c == "DoS":
        disc = np.random.randint(low=1, high=8, size=10)
    elif c == "PortScan":
        disc = np.random.randint(low=0, high=11, size=10)
    elif c == "BruteForce":
        disc = np.random.randint(low=0, high=9, size=10)
    else:
        disc = np.random.randint(low=0, high=6, size=10)

    # 7 binary flags
    if c == "Normal":
        bin_p = 0.1
    elif c == "DoS":
        bin_p = 0.4
    elif c == "PortScan":
        bin_p = 0.3
    elif c == "BruteForce":
        bin_p = 0.5
    else:
        bin_p = 0.1
    bin_flags = np.random.binomial(n=1, p=bin_p, size=7)

    # Concatenate to make 57 features
    features = np.concatenate([cont, disc.astype(float), bin_flags.astype(float)])
    assert features.shape[0] == N_FEATURES
    X[i, :] = features

# Build DataFrame with feature names f1..f57 plus ClassLabel
columns = [f"f{i}" for i in range(1, N_FEATURES + 1)]
df = pd.DataFrame(X, columns=columns)
df["ClassLabel"] = y

df.to_csv("internal_iiot_dataset.csv", index=False)
print("Saved internal_iiot_dataset.csv with shape:", df.shape)
