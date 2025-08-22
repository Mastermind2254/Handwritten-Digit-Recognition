import numpy as np
import Preprocessing as ps

# Load the data
X_train, Y_train, X_t = ps.load_the_data()

# Initialize Parameters
def init_params():
    W1 = np.random.randn(256,784) * ((2/784)**0.5)
    b1 = np.zeros((256,1))
    W2 = np.random.randn(10,256) * ((2/256)**0.5)
    b2 = np.zeros((10,1))

    params = {
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b2": b2
    }
    return params

# ReLU
def Relu(Z):
    A = np.maximum(Z,0)
    return A

def dRelu(Z):
    return (Z > 0).astype(float)

# Softmax
def Softmax(Z):
    Z_shifted = Z - np.max(Z, axis=0, keepdims=True)
    expZ = np.exp(Z_shifted)
    A = expZ/np.sum(expZ, axis=0, keepdims=True)
    return A


# Forward Propagation
def forward_prop(params,X):
    W1 = params["W1"]
    b1 = params["b1"]
    W2 = params["W2"]
    b2 = params["b2"]
    Z1 = np.dot(W1,X) + b1
    A1 = Relu(Z1)
    Z2 = np.dot(W2,A1) + b2
    A2 = Softmax(Z2)

    cache = {"Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2}
    return A2, cache

# Cost Function
def compute_cost(A2, Y):
    m = Y.shape[0]
    logprobs = -np.log(A2[Y, range(m)] + 1e-9)   # take probs of correct labels
    cost = np.sum(logprobs) / m
    return cost

# Backprop
def backward_prop(params, cache, X, Y):
    m = X.shape[1]
    W1, W2 = params["W1"], params["W2"]
    A1, A2, Z1 = cache["A1"], cache["A2"], cache["Z1"]

    dZ2 = A2.copy()
    dZ2[Y, range(m)] -= 1
    dZ2 /= m

    dW2 = np.dot(dZ2, A1.T)
    db2 = np.sum(dZ2, axis=1, keepdims=True)
    dA1 = np.dot(W2.T, dZ2)
    dZ1 = dA1 * dRelu(Z1)
    dW1 = np.dot(dZ1, X.T)
    db1 = np.sum(dZ1, axis=1, keepdims=True)

    grads = {"dW1":dW1, "db1":db1, "dW2":dW2, "db2":db2}
    return grads

# Update
def update_params(params, grads, lr=0.01):
    for key in params:
        params[key] -= lr * grads["d"+key]
    return params

# Training function
def train_network(X, Y, epochs=500, lr=0.01, batch_size=1000, print_cost=True):
    params = init_params()
    m = X.shape[1]  # number of training examples
    costs = []

    for epoch in range(epochs):
        for i in range(0, m, batch_size):
            # Take slice of batch
            X_batch = X[:, i:i+batch_size]
            Y_batch = Y[i:i+batch_size]

            # Forward propagation
            A2, cache = forward_prop(params, X_batch)

            # Compute cost (optional: per batch)
            cost = compute_cost(A2, Y_batch)

            # Backward propagation
            grads = backward_prop(params, cache, X_batch, Y_batch)

            # Update parameters
            params = update_params(params, grads, lr)

        # Save last batch’s cost (or average all batches if you want more accurate)
        costs.append(cost)
        if print_cost and epoch % 100 == 0:
            print(f"Cost after epoch {epoch}: {cost}")

    return params, costs
