# Modules
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Loading the Data
train_df = pd.read_csv("./Data/train.csv")
test_df = pd.read_csv("./Data/test.csv")

# Conversion into numpy arrays and feeding into algorithm
def load_the_data():
    X_train = train_df.drop("label", axis=1).to_numpy().T
    Y_train = train_df["label"].to_numpy()
    X_test = test_df.to_numpy().T
    X_train = X_train / 255.0
    X_test = X_test / 255.0
    return X_train,Y_train,X_test
    
# To get shapes
def get_shapes(X_train,Y_train,X_test):
    print("The shape of X_train:",X_train.shape)
    print("The shape of Y_train:",Y_train.shape)
    print("The shape of X_test:",X_test.shape)

# Images display
def get_images(X_train,Y_train):
    H, W = 28, 28
    rows, cols = 10, 10
    fig, axes = plt.subplots(rows, cols, figsize=(12,12))
    for i,ax in enumerate(axes.flat):
        vector = X_train[:,i]
        label = Y_train[i]
        image = vector.reshape(H,W)
        ax.imshow(image, cmap="gray")
        ax.set_xlabel(str(label))
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.show()

# main
if __name__ == "__main__":
    print(train_df.head())
    print(test_df.head())
    X_train,Y_train,X_test = load_the_data()
    get_shapes(X_train,Y_train,X_test)
    get_images(X_train,Y_train)