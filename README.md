# Handwritten-Digit-Recognition

The handwritten digit recognition is a classic project in Deep Learning. So I too decided to build it as one of my starting projects. 

The model is a 2 layer neural network built using only numpy for the model architecture. Pandas and Matplotlib were used for loading the data and visualizing the data respectively.

The dataset used is from [kaggle](https://www.kaggle.com/datasets/bhavikjikadara/handwritten-digit-recognition?resource=download).
It is quite large with 42000 training examples and the model was trained in batches of thousands.

The input layer of the neural network has 784 units corresponding to the 784 features of the image vector (28×28 for grayscale). The hidden layer has 256 units and has the ReLU activation function and the output layer has 10 units using softmax activation characteristic of the handwritten digit classification model.

The model achieved around 96% accuracy on the training set and a training data set used as the test set from the sample data on google colab. 

## Training set visualization
<img width="1366" height="703" alt="Figure_test" src="https://github.com/user-attachments/assets/09e84ca5-f3d1-4158-bc84-a6631b57d0c1" />

## Model Predictions on test set visualization
<img width="1366" height="703" alt="Figure_1" src="https://github.com/user-attachments/assets/e2b07da0-55e9-4f36-813a-44532c22dcbb" />
 
