import sys
import pandas as pd
import matplotlib.pyplot as plt

column_names = [
    "Index", "Hogwarts House", "First Name", "Last Name", "Birthday", "Best Hand",
    "Arithmancy", "Astronomy", "Herbology", "Defense Against the Dark Arts",
    "Divination", "Muggle Studies", "Ancient Runes", "History of Magic",
    "Transfiguration", "Potions", "Care of Magical Creatures", "Charms", "Flying"
]

courses = column_names[6:]

dataFrame = pd.read_csv(sys.argv[1])
if "Hogwarts House" not in dataFrame.columns:
    dataFrame = pd.read_csv(sys.argv[1], header=None, names=column_names)


def correlation(x, y):
    mean_x = sum(x) / len(x)
    mean_y = sum(y) / len(y)

    numerator = 0
    for i in range(len(x)):
        numerator += (x[i] - mean_x) * (y[i] - mean_y)

    sum_sq_x = 0
    sum_sq_y = 0
    for i in range(len(x)):
        sum_sq_x += (x[i] - mean_x) ** 2
        sum_sq_y += (y[i] - mean_y) ** 2

    return numerator / (sum_sq_x ** 0.5 * sum_sq_y ** 0.5)


# check every pair of courses, keep the one with the highest correlation
best_pair = None
best_score = 0

for i in range(len(courses)):
    for j in range(i + 1, len(courses)):
        course_a = courses[i]
        course_b = courses[j]

        pair_data = dataFrame[[course_a, course_b]].dropna()
        x = pair_data[course_a].values
        y = pair_data[course_b].values

        score = correlation(x, y)

        if abs(score) > abs(best_score):
            best_score = score
            best_pair = (course_a, course_b)

print("Most similar features:", best_pair, "correlation =", best_score)

course_a, course_b = best_pair
plt.figure(figsize=(8, 6))
plt.scatter(dataFrame[course_a], dataFrame[course_b], alpha=0.5)
plt.xlabel(course_a)
plt.ylabel(course_b)
plt.show()