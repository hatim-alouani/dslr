import sys
import pandas as pd
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def predict_probability(x, weights):
    z = np.dot(x, weights)
    return sigmoid(z)

weights_df = pd.read_csv(sys.argv[2], index_col=0)

houses = [c for c in weights_df.columns if c not in ("min", "max")]

column_names = [
    "Index", "Hogwarts House", "First Name", "Last Name", "Birthday", "Best Hand",
    "Arithmancy", "Astronomy", "Herbology", "Defense Against the Dark Arts",
    "Divination", "Muggle Studies", "Ancient Runes", "History of Magic",
    "Transfiguration", "Potions", "Care of Magical Creatures", "Charms", "Flying"
]

features = [
    "Arithmancy", "Astronomy", "Herbology", "Defense Against the Dark Arts",
    "Divination", "Muggle Studies", "Ancient Runes", "History of Magic",
    "Transfiguration", "Potions", "Care of Magical Creatures", "Charms", "Flying"
]

dataFrame = pd.read_csv(sys.argv[1])

index_col = dataFrame["Index"].values

x = dataFrame[features].values

x_min = weights_df.loc[features, "min"].values
x_max = weights_df.loc[features, "max"].values

for j in range(x.shape[1]):
    col = x[:, j]
    nan_mask = np.isnan(col)
    col[nan_mask] = (x_min[j] + x_max[j]) / 2
    x[:, j] = col

x = (x - x_min) / (x_max - x_min)

x = np.hstack([np.ones((x.shape[0], 1)), x])

probs = np.column_stack([
    predict_probability(x, weights_df.loc[["bias"] + features, house].values)
    for house in houses
])

predicted_indices = np.argmax(probs, axis=1)
predictions = [houses[i] for i in predicted_indices]

result = pd.DataFrame({
    "Index": index_col,
    "Hogwarts House": predictions
})
result.to_csv("houses.csv", index=False)

print("Predictions saved to houses.csv")
print(result.head(10))