import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import nn_batch

df = pd.read_csv("example/test.csv")

# simple classification problem
X = df.iloc[:, :-1]
y = df.iloc[:, -1]
num_of_classes: int = 4 # can be directly evaluated using y

def one_hot_encode(y: np.ndarray, num_classes: int) -> nn_batch.Matrix:
    labels = np.asarray(y).reshape(-1).astype(int)
    encoded = np.zeros((labels.shape[0], num_classes))
    encoded[np.arange(labels.shape[0]), labels] = 1
    return encoded

# (batch, 30) . (30, 3) => (batch, 3) . (3, 6) => (batch, 6) . (6, 3) => (batch, 3)
architecture: list[nn_batch.LayerArch] = [
    nn_batch.LayerArch(len(X.columns), 9, nn_batch.ActivationFunction.RELU),
    nn_batch.LayerArch(9, 12, nn_batch.ActivationFunction.RELU),
    nn_batch.LayerArch(12, 9, nn_batch.ActivationFunction.RELU),
    nn_batch.LayerArch(9, 6, nn_batch.ActivationFunction.RELU),
    nn_batch.LayerArch(6, num_of_classes, nn_batch.ActivationFunction.SOFTMAX),
]

X_train: nn_batch.Matrix = X.to_numpy()
y_train: nn_batch.Matrix = one_hot_encode(y.to_numpy(), num_of_classes)

# print(X_train[:5], y_train[:5], len(X.columns)) # temp
layers, error = nn_batch.train(X_train, y_train, architecture, nn_batch.LossFunction.CATEGORICAL_CROSS_ENTROPY, 32, epochs=10)

df_test = pd.read_csv("example/test.csv")
X_Test = df.iloc[:, 1:-1]
y_Test = df.iloc[:, -1]

X_test: nn_batch.Matrix = X.to_numpy()
y_test: nn_batch.Matrix = one_hot_encode(y.to_numpy(), num_of_classes)
result: list[float] = []

def accuracy_calculation(y: nn_batch.Matrix, y_hat: nn_batch.Matrix) -> float:
    return float(np.mean(np.argmax(y, axis=1) == np.argmax(y_hat, axis=1)))

for idx, x_test in enumerate(X_test):
    y_pred = nn_batch.forward_pass(np.array([x_test]), layers)
    acc = accuracy_calculation(np.array([y_test[idx]]), np.array([y_pred]))
    result.append(acc)

plt.plot(error)
plt.show()
