import sys
import math
import pandas as pd
import numpy as np

#math formulat 
# sigmoid(z) = 1 / (1 + e^-z) 
# z = ∑(f.w)
# gradient = (1/m) * ∑(y_pred - y) * x
# weights = ∑weights - learning_rate * gradient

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

column_names = [
    "Index", "Hogwarts House", "First Name", "Last Name", "Birthday", "Best Hand",
    "Arithmancy", "Astronomy", "Herbology", "Defense Against the Dark Arts",
    "Divination", "Muggle Studies", "Ancient Runes", "History of Magic",
    "Transfiguration", "Potions", "Care of Magical Creatures", "Charms", "Flying"
]

dataFrame = pd.read_csv(sys.argv[1], header=None, names=column_names)

features = [
    "Arithmancy", "Astronomy", "Herbology", "Defense Against the Dark Arts",
    "Divination", "Muggle Studies", "Ancient Runes", "History of Magic",
    "Transfiguration", "Potions", "Care of Magical Creatures", "Charms", "Flying"
]

target = "Hogwarts House"

dataFrame = dataFrame.dropna(subset=features + [target])

x = dataFrame[features].values
y = dataFrame[target].values

x_min = x.min(axis=0)
x_max = x.max(axis=0)
x = (x - x_min) / (x_max - x_min)

x = np.hstack([np.ones((x.shape[0], 1)), x])

houses = np.unique(y)
learning_rate = 0.02
iterations = 1000

all_weights = {}
for house in houses:
    y_binary = np.where(y == house, 1, 0)
    weights = np.zeros(len(x[0]))
    weights = gradient_descent(x, y_binary, weights, learning_rate, iterations)
    all_weights[house] = weights

weights_df = pd.DataFrame(all_weights, index=["bias"] + features)
weights_df["min"] = [0] + list(x_min)
weights_df["max"] = [0] + list(x_max)
weights_df.to_csv("weights.csv")

print("Training complete. Weights saved to weights.csv")
print(weights_df)