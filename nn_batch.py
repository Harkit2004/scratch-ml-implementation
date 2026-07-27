import numpy as np
from enum import Enum
from typing import Tuple, Any
import pickle

class ActivationFunction(Enum):
    RELU = 1
    TANH = 2
    SOFTMAX = 3
    SIGMOID = 4

class LossFunction(Enum):
    CATEGORICAL_CROSS_ENTROPY = 1
    BINARY_CROSS_ENTROPY = 2
    MEAN_SQUARE = 3
    MEAN_ABSOLUTE = 4

type Tensor = np.ndarray[Tuple[int, int, int], np.dtype[np.float64]]
type Matrix = np.ndarray[Tuple[int, int], np.dtype[np.float64]]

class LayerArch:
    def __init__(self, input_dims: int, output_dims: int, activation_function: ActivationFunction):
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.activation_function = activation_function

class Layer:
    def __init__(self, weights: Matrix, bias: Matrix, activation: ActivationFunction):
        self.weights = weights
        self.bias = bias
        self.activation = activation
        self.output_before_act: Matrix = np.array([[]])
        self.input: Matrix = np.array([[]])
        self.dW: Matrix = np.array([[]])
        self.dB: Matrix = np.array([[]])

def init_layer(arch: list[LayerArch]) -> list[Layer]:
    layers: list[Layer] = []
    for l in arch:
        layers.append(
            Layer(np.random.randn(l.input_dims, l.output_dims) * 0.1,
                np.random.randn(1, l.output_dims) * 0.1, 
                l.activation_function)
            )
    return layers

def tanh(z: Matrix) -> Matrix:
    return np.tanh(z)

def softmax(z: Matrix) -> Matrix:
    z_shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def relu(z: Matrix) -> Matrix:
    return np.maximum(0, z)

def sigmoid(z: Matrix) -> Matrix:
    results = np.zeros_like(z)
    for i in range(z.shape[0]):
        results[i] = 1 / (1 + np.exp(-(z[i])))
    return results

def derivative_tanh(z_curr: Matrix, dA: Matrix) -> Matrix:
	return 1 - (np.tanh(z_curr) ** 2)

def derivative_sigmoid(z_curr: Matrix, dA: Matrix) -> Matrix:
    sig = sigmoid(z_curr)
    return sig * (1 - sig)

def derivative_relu(z_curr: Matrix, dA: Matrix) -> Matrix:
	val = np.array(dA, copy = True)
	val[z_curr <= 0] = 0
	return val

def derivative_softmax(z_curr: Matrix, dA: Matrix) -> Matrix:
    results = np.zeros_like(z_curr)
    for i in range(z_curr.shape[0]):
        soft_max = softmax(z_curr[i])
        results[i] = soft_max * (dA[i] - np.sum(dA[i] * softmax(z_curr[i])))
    return results

def categorical_cross_entropy_loss(y: Matrix, y_hat: Matrix) -> float:
    results = np.zeros(y.shape[0])
    y_hat = np.clip(y_hat, 1e-15, 1 - 1e-15) # avoid log(0)
    for i in range(y.shape[0]):
        results[i] = -np.sum(y[i] * np.log(y_hat[i]))
    return float(np.mean(results))

def categorical_cross_entropy_loss_derivative(y: Matrix, y_hat: Matrix) -> Matrix:
    m = y.shape[0]
    # Clip to avoid division by 0
    y_hat = np.clip(y_hat, 1e-15, 1 - 1e-15)
    return -(y / y_hat) / m # divide by m to normalize

def binary_cross_entropy_loss(y: Matrix, y_hat: Matrix) -> float:
    y_hat = np.clip(y_hat, 1e-15, 1 - 1e-15) # avoid log(0)
    return float(np.mean(-(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))))

def binary_cross_entropy_loss_derivative(y: Matrix, y_hat: Matrix) -> Matrix:
    m = y.shape[0]
    # Clip to avoid division by 0
    y_hat = np.clip(y_hat, 1e-15, 1 - 1e-15)
    return (-(y / y_hat) + ((1 - y) / (1 - y_hat))) / m # divide by m to normalize

# REGRESSION
def mse_loss(y: Matrix, y_hat: Matrix) -> float:
    results = np.zeros(y.shape[0])
    for i in range(y.shape[0]):
        n = y[i].shape[0]
        results[i] = (1 / n) * np.sum(np.square(y[i] - y_hat[i]))
    return float(np.mean(results))

def mse_loss_derivative(y: Matrix, y_hat: Matrix) -> Matrix:
    results = np.zeros_like(y)
    for i in range(y.shape[0]):
        n = y[i].shape[0]
        results[i] = (2 / n) * (y_hat[i] - y[i])
    return results / y.shape[0] # divide to normalize

def mae_loss(y: Matrix, y_hat: Matrix) -> float:
    results = np.zeros(y.shape[0])
    for i in range(y.shape[0]):
        n = y[i].shape[0]
        results[i] = (1 / n) * np.sum(np.abs(y[i] - y_hat[i]))
    return float(np.mean(results))

def mae_loss_derivative(y: Matrix, y_hat: Matrix) -> Matrix:
    results = np.zeros_like(y)
    for i in range(y.shape[0]):
        n = y[i].shape[0]
        results[i] = np.sign(y_hat[i] - y[i]) / n
    return results / y.shape[0] # divide to normalize

def loss_function_derivative(y: Matrix, y_hat: Matrix, loss_function: LossFunction) -> Matrix:
	if loss_function == LossFunction.CATEGORICAL_CROSS_ENTROPY:
		return categorical_cross_entropy_loss_derivative(y, y_hat)
	if loss_function == LossFunction.BINARY_CROSS_ENTROPY:
		return binary_cross_entropy_loss_derivative(y, y_hat)
	if loss_function == LossFunction.MEAN_SQUARE:
		return mse_loss_derivative(y, y_hat)
	if loss_function == LossFunction.MEAN_ABSOLUTE:
		return mae_loss_derivative(y, y_hat)
	exit("Unsupported loss function")

def loss_function(y: Matrix, y_hat: Matrix, loss_function: LossFunction) -> float:
    if loss_function == LossFunction.CATEGORICAL_CROSS_ENTROPY:
        return categorical_cross_entropy_loss(y, y_hat)
    if loss_function == LossFunction.BINARY_CROSS_ENTROPY:
        return binary_cross_entropy_loss(y, y_hat)
    if loss_function == LossFunction.MEAN_SQUARE:
        return mse_loss(y, y_hat)
    if loss_function == LossFunction.MEAN_ABSOLUTE:
        return mae_loss(y, y_hat)
    exit("Unsupported loss function")

def single_layer_forward_pass(inputs: Matrix, weights: Matrix, bias: Matrix, activation: ActivationFunction) -> Tuple[Matrix, Matrix]:
    activation_func = None
    z: Matrix = np.zeros((inputs.shape[0], weights.shape[1]))
    for i in range(inputs.shape[0]):
        z[i] = np.dot(inputs[i], weights) + bias
    if activation == ActivationFunction.TANH:
        activation_func = tanh
    elif activation == ActivationFunction.SOFTMAX:
        activation_func = softmax
    elif activation == ActivationFunction.RELU:
        activation_func = relu
    elif activation == ActivationFunction.SIGMOID:
        activation_func = sigmoid
    if not activation_func:
        exit("Activation function set in the architecture is faulty")
    a = activation_func(z)
    return z, a

def forward_pass(x: Matrix, layers: list[Layer]) -> Matrix:
    x_curr = x
    for idx, layer in enumerate(layers):
        func_type = layer.activation
        layers[idx].input = x_curr
        z, x_curr = single_layer_forward_pass(x_curr, layer.weights, layer.bias, func_type)
        layers[idx].output_before_act = z
    return x_curr

def single_layer_backward_pass(output_derivative: Matrix, z: Matrix, weights: Matrix, inputs: Matrix, func_type: ActivationFunction, skip: bool):
    derivative_activation_func = None
    if func_type == ActivationFunction.TANH:
        derivative_activation_func = derivative_tanh
    elif func_type == ActivationFunction.SOFTMAX:
        derivative_activation_func = derivative_softmax
    elif func_type == ActivationFunction.RELU:
        derivative_activation_func = derivative_relu
        output_derivative = derivative_relu(z, output_derivative)
        skip = True
    elif func_type == ActivationFunction.SIGMOID:
        derivative_activation_func = derivative_sigmoid
    
    if not derivative_activation_func:
        exit("Activation function set in the architecture is faulty")

    if skip:
        dZ = output_derivative
    else:
        dZ = output_derivative * derivative_activation_func(z, output_derivative)

    dB = np.sum(dZ, axis=0, keepdims=True)
    dW = np.dot(inputs.T, dZ)
    input_derivative = np.dot(dZ, weights.T)
    return dB, dW, input_derivative 

def backward_pass(y: Matrix, y_hat: Matrix, layers: list[Layer], output_layer_act: ActivationFunction, loss_fun: LossFunction):
    skip = False
    if output_layer_act == ActivationFunction.SOFTMAX and loss_fun == LossFunction.CATEGORICAL_CROSS_ENTROPY:
        dA_curr: Matrix = (y_hat - y) / y.shape[0] # normalize
        skip = True
    elif output_layer_act == ActivationFunction.SIGMOID and loss_fun == LossFunction.BINARY_CROSS_ENTROPY:
        dA_curr: Matrix = (y_hat - y) / (y.shape[0] * y.shape[1]) # normalize and multiply by output for multi-output classification
        skip = True
    else:
        dA_curr: Matrix = loss_function_derivative(y, y_hat, loss_fun)
    for idx, layer in list(enumerate(layers))[::-1]:
            func_type = layer.activation
            dB, dW, dA_curr = single_layer_backward_pass(dA_curr, layers[idx].output_before_act, layers[idx].weights, layers[idx].input, func_type, skip)
            layers[idx].dB = dB
            layers[idx].dW = dW
            if skip:
                skip = False

def update_layers(layers: list[Layer], learning_rate: float):
    new_layers: list[Layer] = []
    for idx in range(len(layers)):
        new_layers.append(
            Layer(
                layers[idx].weights - learning_rate * layers[idx].dW,
                layers[idx].bias - learning_rate * layers[idx].dB,
                layers[idx].activation
            )
        )
    return new_layers

def train(x: Matrix, y: Matrix, arch: list[LayerArch], loss_fun: LossFunction, batch: int, learning_rate: float = 0.001, epochs: int = 10, seed: int = 42) -> Tuple[list[Layer], list[float]]:
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(x))
    x_shuffled: Matrix = np.asarray(x)[permutation]
    y_shuffled: Matrix = np.asarray(y)[permutation]
    layers: list[Layer] = init_layer(arch)
    errors: list[float] = []
    for _ in range(0, epochs):
        epoch_loss = 0.0
        batch_size = batch if batch > 0 else len(x_shuffled)
        batch_count = 0
        for start in range(0, len(x_shuffled), batch_size):
            end = start + batch_size
            x_batch = x_shuffled[start:end]
            y_batch = y_shuffled[start:end]
            y_hat: Matrix = forward_pass(x_batch, layers)
            backward_pass(y_batch, y_hat, layers, arch[-1].activation_function, loss_fun)
            layers = update_layers(layers, learning_rate)
            epoch_loss += loss_function(y_batch, y_hat, loss_fun)
            batch_count += 1
        errors.append(epoch_loss / max(1, batch_count))
    return layers, errors

def save_model(path: str, layers: list[Layer], arch: list[LayerArch], loss_fun: LossFunction, seed: int):
    payload = {
        "metadata": {
            "architecture": [
                {
                    "input_dims": layer.input_dims,
                    "output_dims": layer.output_dims,
                    "activation_function": layer.activation_function.name,
                }
                for layer in arch
            ],
            "loss_function": loss_fun.name,
            "seed": seed,
        },
        "layers": layers,
    }

    with open(path, "wb") as f:
        pickle.dump(payload, f)

def load_model(path: str) -> Tuple[list[Layer], dict[str, Any]]:
    with open(path, "rb") as f:
        payload = pickle.load(f)

    try:
        layers = list[Layer](payload["layers"])
        metadata = dict[str, Any](payload["metadata"])
    except:
        exit("metadata and/or layers loading failed")
    return layers, metadata
