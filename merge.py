import numpy as np
import csv

def load_data_set(filename):
    data = np.loadtxt(filename, delimiter=",")
    return data

data1 = load_data_set("numbersSoftMediumHardBigAirBiggerTapup.csv")
data2 = load_data_set("air1.csv")
data3 = load_data_set("air2.csv")
data4 = load_data_set("air3.csv")

# Concatenate the arrays vertically
merged = np.vstack([data1, data2, data3, data4])

# Sort by the first column (class labels)
merged = merged[merged[:, 0].argsort()]

np.savetxt('merged.csv', merged, delimiter=',')
