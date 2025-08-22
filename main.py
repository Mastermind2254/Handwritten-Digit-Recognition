from Preprocessing import load_the_data, get_shapes, get_images
from Functions import train_network
from Predict import predict, accuracy
import pickle

# Load
X_train, Y_train, X_test = load_the_data()
get_shapes(X_train, Y_train, X_test)
get_images(X_train, Y_train)

# Train
params, costs = train_network(X_train, Y_train, epochs=500, lr=0.01)

with open("model.pkl", "wb") as f:
    pickle.dump(params, f)

# Evaluate
train_preds = predict(X_train, params)
print("Train accuracy:", accuracy(train_preds, Y_train))

