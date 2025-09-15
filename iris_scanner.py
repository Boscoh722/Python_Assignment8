import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import sys

# Task 1: Load and Explore the Dataset
try:
    # Load Iris dataset from sklearn
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

    # Display first few rows
    print("First 5 rows of the dataset:")
    print(df.head())

    # Explore structure: data types and missing values
    print("\nDataset Info:")
    print(df.info())

    # Check for missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Handle missing values (if any)
    if df.isnull().sum().sum() > 0:
        df = df.fillna(df.mean(numeric_only=True))
        print("\nMissing values filled with column means.")
    else:
        print("\nNo missing values found.")

except FileNotFoundError:
    print("Error: Dataset file not found.")
    sys.exit(1)
except Exception as e:
    print(f"Error during data loading: {e}")
    sys.exit(1)

# Task 2: Basic Data Analysis
# Compute basic statistics for numerical columns
print("\nBasic Statistics:")
print(df.describe())

# Group by species and compute mean for each numerical column
print("\nMean of numerical columns by species:")
group_means = df.groupby('species').mean()
print(group_means)

# Observations
print("\nObservations from Analysis:")
print("- The dataset contains 150 samples with 4 numerical features and 1 categorical feature (species).")
print("- No missing values were found, so no cleaning was necessary.")
print("- The mean petal length varies significantly across species, with virginica having the highest average.")

# Task 3: Data Visualization
# Set Seaborn style for better aesthetics
sns.set(style="whitegrid")

# 1. Line Chart: Average feature values per species
plt.figure(figsize=(10, 6))
for column in df.columns[:-1]:  # Exclude species column
    plt.plot(group_means.index, group_means[column], marker='o', label=column)
plt.title('Average Feature Values by Species')
plt.xlabel('Species')
plt.ylabel('Measurement (cm)')
plt.legend()
plt.savefig('line_chart.png')
plt.close()

# 2. Bar Chart: Average petal length per species
plt.figure(figsize=(8, 6))
sns.barplot(x=group_means.index, y=group_means['petal length (cm)'])
plt.title('Average Petal Length by Species')
plt.xlabel('Species')
plt.ylabel('Petal Length (cm)')
plt.savefig('bar_chart.png')
plt.close()

# 3. Histogram: Distribution of sepal length
plt.figure(figsize=(8, 6))
sns.histplot(df['sepal length (cm)'], bins=20, kde=True)
plt.title('Distribution of Sepal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Frequency')
plt.savefig('histogram.png')
plt.close()

# 4. Scatter Plot: Sepal length vs. Petal length
plt.figure(figsize=(8, 6))
sns.scatterplot(x=df['sepal length (cm)'], y=df['petal length (cm)'], hue=df['species'], style=df['species'])
plt.title('Sepal Length vs. Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.savefig('scatter_plot.png')
plt.close()

print("\nVisualizations created and saved as PNG files.")
print("Findings:")
print("- The line chart shows that virginica has the highest average measurements for most features.")
print("- The bar chart confirms that virginica has the longest average petal length, followed by versicolor and setosa.")
print("- The histogram indicates that sepal length is roughly normally distributed with a slight right skew.")
print("- The scatter plot reveals clear separation between species based on sepal and petal length, with virginica having larger measurements.")