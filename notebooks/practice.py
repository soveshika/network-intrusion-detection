import pandas as pd
import numpy as np 
import os 

# Load data
data_path = '../data/'
dfs = []
for file in os.listdir(data_path):
    if file.endswith('.csv'):
        df = pd.read_csv(data_path + file, low_memory = false)
        dfs.append(df)
data = pd.concat ( dfs, ignore_index = True)
# Clean data
data = data.dropna()
data = data.replace ([np.inf, -np.inf], np.nan)
data = data.dropna()

# Split X and y
X = data.drop('Label', axis =1)
y = data [' Label']


