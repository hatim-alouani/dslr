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
colors_by_house = {}
color_list = ["red", "gold", "blue", "green"]
for i in range(len(houses)):
    colors_by_house[houses[i]] = color_list[i]

point_colors = []
for house in dataFrame["Hogwarts House"]:
    point_colors.append(colors_by_house.get(house, "gray"))

pd.plotting.scatter_matrix(dataFrame[courses], c=point_colors, figsize=(15, 15), s=5, alpha=0.5)
plt.show()