# AI & ML Internship – Elevate Labs

## Task 1: Data Cleaning and Preprocessing

### 1. Objective
The objective of this project is to learn how to clean and prepare raw data for Machine Learning.

### 2. Dataset
Titanic Dataset – This dataset contains passenger information, including age, gender, passenger class, fare and survival status.

### 3. Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Visual Studio Code

### 4. Tasks Performed

**1. Data Loading and Exploration**
- Imported the Titanic dataset using Pandas.
- Explored the first five rows.
- Checked dataset information, data types and missing values.

**2. Handling Missing Values**
- Used median imputation for numerical columns.
- Used mode imputation for categorical columns.
- Removed the Cabin column because it contained many missing values.

**3. Encoding Categorical Variables**
- Applied One-Hot Encoding.
- Converted categorical values into numerical format.

**4. Feature Scaling**
- Applied StandardScaler to standardize numerical features.

**5. Outlier Detection and Removal**
- Used boxplots to visualize outliers.
- Applied the Interquartile Range (IQR) method to detect and remove outliers.

### 5. Project Structure
- dataset/ – Original Titanic dataset.
- outputs/ – Cleaned dataset and visualization images.
- data_cleaning.py – Main Python source code.
- requirements.txt – Required Python libraries.

### 6. How to Run the Project

Install the required libraries:

`pip install -r requirements.txt`

Run the Python program:

`python data_cleaning.py`

### 7. Output
- Cleaned Titanic dataset.
- Missing value analysis.
- Before and after outlier visualization.
- Standardized numerical features.

### 8. Conclusion
This project helped me understand the importance of data cleaning and preprocessing in Machine Learning. I learned how to handle missing values, encode categorical variables, standardize numerical features and detect outliers.

## Project Screenshots

## Project Screenshots

### 1. Python Code
![Python Code](<Screenshots/Screenshot -01.png>)

### 2. Execution Output
![Execution Output](<Screenshots/Screenshot -02.png>)

### 3. Data Cleaning Process
![Data Cleaning Process](<Screenshots/Screenshot -03.png>)

### 4. Final Output
![Final Output](<Screenshots/Screenshot -04.png>)

### 5. Outliers Before Removal
![Outliers Before Removal](<Screenshots/Outliers before removal.png>)

### 6. Outliers After Removal
![Outliers After Removal](<Screenshots/Outliers after removal.png>)
