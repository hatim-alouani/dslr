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

houses = dataFrame["Hogwarts House"].dropna().unique()

# for each course, compare the average score of each house.
# if the 4 houses have very similar averages, the course is "homogeneous"
best_course = None
best_spread = None

for course in courses:
    house_averages = []

    for house in houses:
        scores = dataFrame[dataFrame["Hogwarts House"] == house][course].dropna()
        average = sum(scores) / len(scores)
        house_averages.append(average)

    overall_average = sum(house_averages) / len(house_averages)
    spread = 0
    for avg in house_averages:
        spread += (avg - overall_average) ** 2

    if best_spread is None or spread < best_spread:
        best_spread = spread
        best_course = course

print("Most homogeneous course across houses:", best_course)

# plot histogram of that course, one color per house
plt.figure(figsize=(8, 6))
for house in houses:
    scores = dataFrame[dataFrame["Hogwarts House"] == house][best_course].dropna()
    plt.hist(scores, alpha=0.5, label=house)

plt.title(best_course)
plt.xlabel("Score")
plt.ylabel("Number of students")
plt.legend()
plt.show()