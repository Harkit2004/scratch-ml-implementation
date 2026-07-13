import math
import numpy as np
import matplotlib.pyplot as plt
from numpy.typing import NDArray

nn_architecture: list[dict[str, str | int]] = [
    {"input_dims": 30, "output_dims": 3, "activation": "tanh"},
    {"input_dims": 3, "output_dims": 6, "activation": "tanh"},
    {"input_dims": 6, "output_dims": 3, "activation": "softmax"},
]

# (1, 30) . (30, 3) => (1, 3) + (1, 3) => (1, 3)

# weights per layer = [[input1_n1w, input1_n2w, input1_n3w...], [input2_n1w, input2_n2w, input2_n3w...]...]
# bias per layer = [[b1, b2, b3, ...]]

# activation functions + activation function derivatives
def tanh(z: NDArray):
	return np.tanh(z)

def derivative_tanh(z_curr: NDArray):
	return 1 - (np.tanh(z_curr) ** 2)

def softmax(z: NDArray):
	div = np.sum(np.exp(z))
	return np.exp(z) / div

# This will not be used because in case of cross-entropy loss you do not need to calculate jacobian(derivate)
# def derivative_softmax(z_curr: NDArray):
# 	div = np.sum(np.exp(z_curr))
# 	dS: list = []
# 	for idx, logit in enumerate(z_curr.flatten()):
# 		si = np.exp(logit) / div
# 		# si * (1 - si) + SUM(-si * sj)
# 		all_sj = np.exp(np.delete(z_curr.flatten(), idx)) / div
# 		dSi = np.insert(((-si) * all_sj), idx, si * (1 - si))
# 		dS.append(dSi)
# 	return np.array(dS)

# single layer forward pass
def single_layer_forward_pass(x, weight, bias, function_type):
	activation_func = None
	z = np.dot(x, weight) + bias
	if function_type == "tanh":
		activation_func = tanh
	else:
		activation_func = softmax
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
def single_layer_backward_pass(dA, z, weight, a_m_1, function_type):
	n = z.shape[0]
	if function_type == "tanh":
		dZ = dA * derivative_tanh(z)
	else:
		dZ = dA
	print("dZ.shape:", dZ.shape)
	dB = np.sum(dZ, axis=0, keepdims=True) / n
	print("dB.shape:", dB.shape)
	dW = np.dot(a_m_1.T, dZ) / n
	dA_m_1 = np.dot(dZ, weight.T)
	return dB, dW, dA_m_1

# full backward pass
def backward_pass(y, y_hat, layers):
	# do not need to do in case of cross-entropy softmax
	# dA_curr = (y / y_hat) - ((1 - y) / (1 - y_hat))
	dA_curr = y_hat - y
	print("y, y_hat and dA_curr:", y.shape, y_hat.shape, dA_curr.shape)
	for idx, layer in list(enumerate(layers))[::-1]:
		print(dA_curr.shape, layers[idx]["z"].shape, layers[idx]["weight"].shape, layers[idx]["a_m_1"].shape)
		func_type = layer["activation"]
		dB, dW, dA_curr = single_layer_backward_pass(dA_curr, layers[idx]["z"], layers[idx]["weight"], layers[idx]["a_m_1"], func_type)
		layers[idx]["dB"] = dB
		layers[idx]["dW"] = dW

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

# loss and accuracy
# categorical cross entropy
# y is one hot encoded, so only one 1 other zeros 
def loss_function(y, y_hat):
	return -np.sum(y * np.log(y_hat))

def train_for_one_sample(x, y, arch, learning_rate = 0.001, epochs = 10):
	# weight, bias, activation, z, a_m_1, dW, dB
	layers: list[dict] = init_layers(arch)
	errors: list = []
	for i in range(epochs):
		y_hat = forward_pass(x, layers)
		print(y_hat)
		backward_pass(y, y_hat, layers)
		update_layers(layers, learning_rate)
		errors.append(loss_function(y, y_hat))
		print("current loss:", errors[-1])
	plt.plot(errors)
	plt.show()

a = np.array(
   [[0, 0, 1, 1, 0, 0,
    0, 1, 0, 0, 1, 0,
    1, 1, 1, 1, 1, 1,
    1, 0, 0, 0, 0, 1,
    1, 0, 0, 0, 0, 1]])
y = np.array([[1, 0, 0]])

train_for_one_sample(a, y, nn_architecture)