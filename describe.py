import sys
import pandas as pd
import numpy as np

column_names = [
    "Index", "Hogwarts House", "First Name", "Last Name", "Birthday", "Best Hand",
    "Arithmancy", "Astronomy", "Herbology", "Defense Against the Dark Arts",
    "Divination", "Muggle Studies", "Ancient Runes", "History of Magic",
    "Transfiguration", "Potions", "Care of Magical Creatures", "Charms", "Flying"
]

# manual functions, no count()/mean()/std()/min()/max() from pandas or numpy

def my_count(values):
    total = 0
    for v in values:
        if not np.isnan(v):
            total += 1
    return total

def my_mean(values):
    total = 0.0
    n = 0
    for v in values:
        if not np.isnan(v):
            total += v
            n += 1
    return total / n

def my_std(values, mean):
    total = 0.0
    n = 0
    for v in values:
        if not np.isnan(v):
            total += (v - mean) ** 2
            n += 1
    return (total / n) ** 0.5

def my_min(values):
    smallest = None
    for v in values:
        if not np.isnan(v):
            if smallest is None or v < smallest:
                smallest = v
    return smallest

def my_max(values):
    largest = None
    for v in values:
        if not np.isnan(v):
            if largest is None or v > largest:
                largest = v
    return largest

def my_percentile(values, p):
    clean = []
    for v in values:
        if not np.isnan(v):
            clean.append(v)
    clean.sort()

    n = len(clean)
    position = p / 100 * (n - 1)
    lower_index = int(position)
    upper_index = lower_index + 1
    if upper_index >= n:
        upper_index = n - 1
    fraction = position - lower_index

    return clean[lower_index] + (clean[upper_index] - clean[lower_index]) * fraction


# --- main ---

dataFrame = pd.read_csv(sys.argv[1])
if "Hogwarts House" not in dataFrame.columns:
    dataFrame = pd.read_csv(sys.argv[1], header=None, names=column_names)

numeric_columns = dataFrame.select_dtypes(include=[np.number]).columns

results = {}
for col in numeric_columns:
    values = dataFrame[col].values.astype(float)
    mean = my_mean(values)

    results[col] = [
        my_count(values),
        mean,
        my_std(values, mean),
        my_min(values),
        my_percentile(values, 25),
        my_percentile(values, 50),
        my_percentile(values, 75),
        my_max(values),
    ]

result_table = pd.DataFrame(results, index=["Count", "Mean", "Std", "Min", "25%", "50%", "75%", "Max"])
print(result_table)