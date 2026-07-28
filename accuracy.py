import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def predict_probability(x, weights):
    return sigmoid(np.dot(x, weights))

column_names = [
    "Index", "Hogwarts House", "First Name", "Last Name", "Birthday", "Best Hand",
    "Arithmancy", "Astronomy", "Herbology", "Defense Against the Dark Arts",
    "Divination", "Muggle Studies", "Ancient Runes", "History of Magic",
    "Transfiguration", "Potions", "Care of Magical Creatures", "Charms", "Flying"
]
features = column_names[6:]

dataFrame = pd.read_csv("dataset_train.csv", header=None, names=column_names)
weights_df = pd.read_csv("weights.csv", index_col=0)
houses = [c for c in weights_df.columns if c not in ("min", "max")]

x = dataFrame[features].values
x_min = weights_df.loc[features, "min"].values
x_max = weights_df.loc[features, "max"].values
x = (x - x_min) / (x_max - x_min)
x = np.hstack([np.ones((x.shape[0], 1)), x])

probs = np.column_stack([
    predict_probability(x, weights_df.loc[["bias"] + features, house].values)
    for house in houses
])
predicted_indices = np.argmax(probs, axis=1)
predictions = [houses[i] for i in predicted_indices]

accuracy = accuracy_score(dataFrame["Hogwarts House"].values, predictions)
print(f"Training accuracy: {accuracy}")