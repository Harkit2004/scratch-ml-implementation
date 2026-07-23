import numpy as np
import matplotlib.pyplot as plt
from numpy.typing import NDArray

# activation functions + activation function derivatives
def tanh(z: NDArray):
	return np.tanh(z)

def softmax(z: NDArray):
	div = np.sum(np.exp(z))
	return np.exp(z) / div

def relu(z: NDArray):
	return np.maximum(0, z)

def sigmoid(z: NDArray):
	return 1 / (1 + np.exp(-z))

def derivative_tanh(z_curr: NDArray, dA):
	return 1 - (np.tanh(z_curr) ** 2)

def derivative_sigmoid(z_curr: NDArray, dA):
    sig = sigmoid(z_curr)
    return sig * (1 - sig)

def derivative_relu(z_curr: NDArray, dA):
	val = np.array(dA, copy = True)
	val[z_curr <= 0] = 0
	return val

# Jacobian construction not needed ever, the softmax only work with vector outputs
# def derivative_softmax(z_curr: NDArray, dA):
# 	div = np.sum(np.exp(z_curr))
# 	dS: list = []
# 	for idx, logit in enumerate(z_curr.flatten()):
# 		si = np.exp(logit) / div
# 		# si * (1 - si) + SUM(-si * sj)
# 		all_sj = np.exp(np.delete(z_curr.flatten(), idx)) / div
# 		dSi = np.insert(((-si) * all_sj), idx, si * (1 - si))
# 		dS.append(dSi)
# 	return np.array(dS)

def derivative_softmax(z_curr: NDArray, dA):
	return softmax(z_curr) * (dA - np.sum(dA * softmax(z_curr)))

# single layer forward pass
def single_layer_forward_pass(x, weight, bias, function_type):
	activation_func = None
	z = np.dot(x, weight) + bias
	if function_type == "tanh":
		activation_func = tanh
	elif function_type == "softmax":
		activation_func = softmax
	elif function_type == "relu":
		activation_func = relu
	elif function_type == "sigmoid":
		activation_func = sigmoid
	if not activation_func:
		exit("Activation function set in the architecture is faulty")
	a = activation_func(z)
	return z, a

# full forward pass
def forward_pass(x, layers):
	x_curr = x
	for idx, layer in enumerate(layers):
		print(x_curr.shape, layer["weight"].shape, layer["bias"].shape) # temp
		func_type = layer["activation"]
		layers[idx]["a_m_1"] = x_curr
		z, x_curr = single_layer_forward_pass(x_curr, layer["weight"], layer["bias"], func_type)
		layers[idx]["z"] = z
	return x_curr

# single layer backward pass
def single_layer_backward_pass(dA, z, weight, a_m_1, function_type, skip_dZ_cal = False):
	n = z.shape[0]
	derivative_activation_func = None
	if function_type == "tanh":
		derivative_activation_func = derivative_tanh
	elif function_type == "softmax":
		derivative_activation_func = derivative_softmax
	elif function_type == "relu":
		derivative_activation_func = derivative_relu
		dA = derivative_relu(z, dA)
		skip_dZ_cal = True
	elif function_type == "sigmoid":
		derivative_activation_func = derivative_sigmoid
	
	if not derivative_activation_func:
		exit("Activation function set in the architecture is faulty")

	if skip_dZ_cal:
		dZ = dA
	else:
		dZ = dA * derivative_activation_func(z, dA)
	print("dZ.shape:", dZ.shape)

	dB = np.sum(dZ, axis=0, keepdims=True) / n
	print("dB.shape:", dB.shape)
	dW = np.dot(a_m_1.T, dZ) / n
	dA_m_1 = np.dot(dZ, weight.T)
	return dB, dW, dA_m_1

# full backward pass
def backward_pass(y, y_hat, layers, out_layer_func, loss_function):
	# dA_curr = (y / y_hat) - ((1 - y) / (1 - y_hat))
	if (out_layer_func == "softmax" and loss_function == categorical_cross_entropy_loss) or (out_layer_func == "sigmoid" and loss_function == binary_cross_entropy_loss):
		dA_curr = y_hat - y
		skip = True
	else:
		dA_curr = loss_function_derivative(y, y_hat, loss_function)
	print("y, y_hat and dA_curr:", y.shape, y_hat.shape, dA_curr.shape)
	for idx, layer in list(enumerate(layers))[::-1]:
		print(dA_curr.shape, layers[idx]["z"].shape, layers[idx]["weight"].shape, layers[idx]["a_m_1"].shape)
		func_type = layer["activation"]
		dB, dW, dA_curr = single_layer_backward_pass(dA_curr, layers[idx]["z"], layers[idx]["weight"], layers[idx]["a_m_1"], func_type, skip)
		layers[idx]["dB"] = dB
		layers[idx]["dW"] = dW
		if skip:
			skip = False

# initialize weights and biases for layers
def init_layers(arch) -> list:
	layers = []
	for layer in arch:
		l = {}
		l["weight"] = np.random.randn(layer["input_dims"], layer["output_dims"]) * 0.1
		l["bias"] = np.random.randn(1, layer["output_dims"]) * 0.1
		l["activation"] = layer["activation"]
		layers.append(l)
	return layers

# update the weights and biases after backward pass
def update_layers(layers, learning_rate):
	for idx in range(len(layers)):
		layers[idx]["weight"] = layers[idx]["weight"] - learning_rate * layers[idx]["dW"]
		layers[idx]["bias"] = layers[idx]["bias"] - learning_rate * layers[idx]["dB"]

# loss for ONE SAMPLE

# CLASSIFICATION

# categorical cross entropy
# y is one hot encoded, so only one 1 other zeros
# example: y = [0, 1], y_hat = [0.222, 0.888]
def categorical_cross_entropy_loss(y, y_hat):
	return -np.sum(y * np.log(y_hat))

def categorical_cross_entropy_loss_derivative(y, y_hat):
	return -(y / y_hat)

# binary cross entropy
# Cannot use one-hot encoded, if you want to use one hot encoded, directly use categorical cross-entropy for 2 classes
# example: y = [1], y_hat = [0.888]
def binary_cross_entropy_loss(y, y_hat):
    return -(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))

def binary_cross_entropy_loss_derivative(y, y_hat):
	return -(y / y_hat) + ((1 - y) / (1 - y_hat))

# REGRESSION

# mean squared error
# example: y = [0, 1], y_hat = [0.222, 0.888]
# example: y = [1], y_hat = [0.888]
def mse_loss(y, y_hat):
	n = y.shape[0]
	return (1 / n) * np.sum(np.square(y - y_hat))

def mse_loss_derivative(y, y_hat):
	n = y.shape[0]
	return (2 / n) * (y_hat - y)

# mean absolute error
# example: y = [0, 1], y_hat = [0.222, 0.888]
# example: y = [1], y_hat = [0.888]
def mae_loss(y, y_hat):
	n = y.shape[0]
	return (1 / n) * np.sum(np.abs(y - y_hat))

def mae_loss_derivative(y, y_hat):
	n = y.shape[0]
	return np.sign(y_hat - y) / n

def train_for_one_sample(x, y, arch, loss_function, learning_rate = 0.001, epochs = 10):
	# weight, bias, activation, z, a_m_1, dW, dB
	layers: list[dict] = init_layers(arch)
	errors: list = []
	for i in range(epochs):
		y_hat = forward_pass(x, layers)
		print(y_hat)
		backward_pass(y, y_hat, layers, arch[-1]["activation"], loss_function)
		update_layers(layers, learning_rate)
		errors.append(loss_function(y, y_hat))
		print("current loss:", errors[-1])
	plt.plot(errors)
	plt.show()

def loss_function_derivative(y, y_hat, loss_function):
	if loss_function == categorical_cross_entropy_loss:
		return categorical_cross_entropy_loss_derivative(y, y_hat)
	if loss_function == binary_cross_entropy_loss:
		return binary_cross_entropy_loss_derivative(y, y_hat)
	if loss_function == mse_loss:
		return mse_loss_derivative(y, y_hat)
	if loss_function == mae_loss:
		return mae_loss_derivative(y, y_hat)
	exit("Unsupported loss function")

nn_architecture: list[dict[str, str | int]] = [
    {"input_dims": 30, "output_dims": 3, "activation": "tanh"},
    {"input_dims": 3, "output_dims": 6, "activation": "tanh"},
    {"input_dims": 6, "output_dims": 3, "activation": "softmax"},
]

# (1, 30) . (30, 3) => (1, 3) . (3, 6) => (1, 6) . (6, 3) => (1, 3)

# weights per layer = [[input1_n1w, input1_n2w, input1_n3w...], [input2_n1w, input2_n2w, input2_n3w...]...]
# bias per layer = [[b1, b2, b3, ...]])
