import numpy as np
import pandas as pd
from Functions import forward_prop
import pickle

def predict(X, params):
    A2, _ = forward_prop(params, X)
    return np.argmax(A2, axis=0)

def accuracy(preds, Y):
    return np.mean(preds == Y) * 100

def accu_newset():
    df = pd.read_csv(r"./Data/mnist_train_small.csv")
    X_new = df.iloc[:,1:].to_numpy().T
    Y_new = df.iloc[:,0].to_numpy()
    with open("model.pkl", "rb") as f:
        params = pickle.load(f)
    A2, _ = forward_prop(params, X_new)
    preds = np.argmax(A2, axis=0)
    print("Predictions:", preds)
    Accu = accuracy(preds,Y_new)
    print("Accuracy:", Accu)

if __name__ == "__main__":
    print("Results from unknown data:")
    accu_newset()
    with open("model.pkl", "rb") as f:
        params = pickle.load(f)
    user_input = input("Enter numbers separated by commas: ")
    X_user = np.array([float(x) for x in user_input.split(',')]).reshape(-1,1)
    A2, _ = forward_prop(params, X_user)
    pred = np.argmax(A2, axis=0)
    print("Prediction:", pred)