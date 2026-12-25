"""
Author: Nirvana

About: This is part of Kaggle's Introduction to Machine Learning Course, where lots of fundamentals of ML were taught
This is my interpretation of the full source code of this course, along with a better trained model
My notes for this is on https://yknirv.neocities.org/blog (setup)
"""

import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

def get_mae_DT(max_leaf_nodes, train_X, val_X, train_y, val_y):
    model = DecisionTreeRegressor(max_leaf_nodes=max_leaf_nodes, random_state=0) # <- for single tree decisions
    model.fit(train_X, train_y)
    preds_val = model.predict(val_X)
    mae = mean_absolute_error(val_y, preds_val)
    return(mae)

def get_mae_RF(train_X, val_X, train_y, val_y):
    model = RandomForestRegressor(random_state=0) # <- for multiple tree decisions
    model.fit(train_X, train_y)
    preds_val = model.predict(val_X)
    mae = mean_absolute_error(val_y, preds_val)
    return(mae)


# load the data and configure it
file_path = "melb_data.csv"
mb_data = pd.read_csv(file_path)
fitlered_data = mb_data.dropna()
mb_features = ['Rooms', 'Bathroom', 'Landsize', 'BuildingArea', 'YearBuilt', 'Lattitude', 'Longtitude']
train_X, val_X, train_y, val_y = train_test_split(fitlered_data[mb_features], fitlered_data.Price, random_state=0)

# Exploring which leaf value is the best for the model, to avoid underfitting and overfitting (after many trials, the exact is 367: 241027)
node_values = [5, 10, 50, 100, 250, 500]
mae_values = {}
best_tree_size = 0
second_best_tree_size = 0

for i in node_values:
    mae = get_mae_DT(i, train_X, val_X, train_y, val_y)
    mae_values[i] = mae
    print("Max leaf nodes: %d  \t\t Mean Absolute Error:  %d" %(i, mae))

for z in mae_values:
    if mae_values[z] == min(mae_values.values()):
        best_tree_size = z
    elif mae_values[z] == sorted(mae_values.values())[1]:
        second_best_tree_size = z


print(f"\nBest tree size: {best_tree_size}")

# Exploring Random Forest
print(f"MAE of Random Forest Regressor: {get_mae_RF(train_X, val_X, train_y, val_y)}")