

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler


# STEP 1: LOAD THE DATASET


df = pd.read_csv("dataset/Titanic-Dataset.csv")

print("Dataset Loaded Successfully!")

# Display first five rows
print("\nFirst Five Rows:")
print(df.head())


# STEP 2: EXPLORE THE DATASET


print("\nDataset Information:")
df.info()

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())


# STEP 3: HANDLE MISSING VALUES


# Fill numerical missing values using median

for column in df.select_dtypes(include=np.number).columns:
    df[column] = df[column].fillna(df[column].median())

# Fill categorical missing values using mode
# Cabin is excluded because it has many missing values
for column in df.select_dtypes(include="object").columns:
    if column != "Cabin" and df[column].isnull().any():
        df[column] = df[column].fillna(df[column].mode()[0])

# Drop Cabin due to a large number of missing values
df.drop(columns=["Cabin"], inplace=True)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())


# STEP 4: VISUALIZE OUTLIERS


plt.figure(figsize=(10, 5))

sns.boxplot(data=df[["Age", "Fare"]])

plt.title("Outliers Before Removal")
plt.savefig("outputs/boxplot_before.png")

plt.show()


# STEP 5: REMOVE OUTLIERS USING IQR


for column in ["Age", "Fare"]:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    df = df[
        (df[column] >= lower_limit) &
        (df[column] <= upper_limit)
    ]

print("\nDataset Shape After Removing Outliers:")
print(df.shape)

# ==========================================
# STEP 6: ENCODE CATEGORICAL VARIABLES
# ==========================================

df = pd.get_dummies(
    df,
    columns=["Sex", "Embarked"],
    drop_first=True,
    dtype=int
)

print("\nCategorical Variables Encoded Successfully!")

# Remove unnecessary columns
df.drop(
    columns=["PassengerId", "Name", "Ticket"],
    inplace=True,
    errors="ignore"
)

# ==========================================
# STEP 7: STANDARDIZE NUMERICAL FEATURES
# ==========================================

scaler = StandardScaler()

# Do not scale the target variable
numerical_columns = df.select_dtypes(
    include=np.number
).columns.drop("Survived", errors="ignore")

df[numerical_columns] = scaler.fit_transform(
    df[numerical_columns]
)

print("\nNumerical Features Standardized Successfully!")

# ==========================================
# STEP 8: VISUALIZE CLEANED DATA
# ==========================================

plt.figure(figsize=(10, 5))

sns.boxplot(data=df[["Age", "Fare"]])

plt.title("Outliers After Removal and Standardization")
plt.savefig("outputs/boxplot_after.png")

plt.show()

# ==========================================
# STEP 9: SAVE CLEANED DATASET
# ==========================================

df.to_csv("outputs/cleaned_titanic.csv", index=False)

print("\nFinal Dataset:")
print(df.head())

print("\nFinal Dataset Shape:")
print(df.shape)

print("\n================================")
print("DATA CLEANING COMPLETED!")
print("================================")
