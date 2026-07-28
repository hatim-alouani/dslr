import math
import pandas as pd
import numpy as np

#math formulat 
# sigmoid(z) = 1 / (1 + e^-z) 
# z = ∑(f.w)
# gradient = (1/m) * ∑(y_pred - y) * x
# weights = ∑weights - learning_rate * gradient

#python code
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def predict_probability(x, weights):
    z = np.dot(x, weights)
    return sigmoid(z)

def gradient_descent(x, y, weights, learning_rate, iterations):
    m = len(y)
    for _ in range(iterations):
        y_pred = predict_probability(x, weights)
        gradient = (1 / m) * np.dot(x.T, (y_pred - y))
        weights = weights - learning_rate * gradient
    return weights

dataFrame = pd.read_csv("dataset_train.csv")
x = dataFrame.iloc[:, :-1].values
y = dataFrame.iloc[:, -1].values

# --- normalization (same technique as your linear regression code) ---
# normalized_x = (x - x_min) / (x_max - x_min)
x_min = x.min(axis=0)
x_max = x.max(axis=0)
x = (x - x_min) / (x_max - x_min)

weights = np.zeros(len(x[0]))
learning_rate = 0.02
iterations = 1000
weights = gradient_descent(x, y, weights, learning_rate, iterations)

newStudent = [75, 60]
# --- apply the SAME normalization to the new student before predicting ---
newStudent = (np.array(newStudent) - x_min) / (x_max - x_min)

probabilite = predict_probability(newStudent, weights)
admit = 1 if probabilite >= 0.5 else 0
print("logistic regression")
if (admit == 1):
    print("admit : oui")
else:
    print("admit : non")