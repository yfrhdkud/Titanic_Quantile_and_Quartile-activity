import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("Titanic Dataset.csv")
print(df.head(10))
print(df.info())

print(df.isnull().sum())

age_q1 = np.quantile(df["Age"], 0.25)
age_q2 = np.quantile(df["Age"], 0.50)
age_q3 = np.quantile(df["Age"], 0.75)

IQR_age = age_q3 - age_q1
print(f"Interquartile range: {IQR_age}")
plt.hist(df["Age"])
plt.ylabel("Count of passengers")
plt.xlabel("Age")
plt.show()

fare_q1 = np.quantile(df["Fare"], 0.25)
fare_q2 = np.quantile(df["Fare"], 0.50)
fare_q3 = np.quantile(df["Fare"], 0.75)

print("Fare quartiles -")
print(f"Q1 -{fare_q1}")
print(f"Q2 -{fare_q2}")
print(f"Q3 -{fare_q3}")

IQR_fare = fare_q3 - fare_q1
print(f"interquartile range: {IQR_fare}")

bins = np.arange(0,250,20)
plt.hist(df["Fare"], bins= bins)
plt.ylabel("Count of passengers")
plt.xlabel("Fare")
plt.xticks(bins)
plt.show()