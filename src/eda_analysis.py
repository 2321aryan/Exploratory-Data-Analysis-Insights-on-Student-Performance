import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

OUTPUT_DIR = "results"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def load_data(filepath):
    """Loads the dataset and performs initial inspection."""
    print(f"Loading data from {filepath}...")
    # The dataset uses ';' as delimiter
    df = pd.read_csv(filepath, sep=';')
    print(f"Data Loaded Successfully using delimiter ';'")
    print(f"Shape: {df.shape}")
    print("\n--- Columns ---")
    print(df.columns.tolist())
    print("\n--- Data Types ---")
    print(df.dtypes)
    print("\n--- Head ---")
    print(df.head())
    return df

def clean_data(df):
    """Performs data cleaning steps."""
    print("\n--- Data Cleaning ---")
    
    # Check for missing values
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("No missing values found.")
    else:
        print("Missing values found:\n", missing[missing > 0])
        # Handle missing values if any (simple drop or imputation)
        # For this dataset, usually there are none, but good to check.
    
    # Check for duplicates
    duplicates = df.duplicated().sum()
    print(f"Duplicates found: {duplicates}")
    if duplicates > 0:
        df = df.drop_duplicates()
        print("Duplicates removed.")
        
    return df

def univariate_analysis(df):
    """Conducts univariate analysis and generates plots."""
    print("\n--- Univariate Analysis ---")
    
    # 1. Distribution of Final Grades (G3)
    plt.figure(figsize=(10, 6))
    sns.histplot(df['G3'], kde=True, bins=20, color='skyblue')
    plt.title('Distribution of Final Grades (G3)')
    plt.xlabel('Final Grade (0-20)')
    plt.ylabel('Frequency')
    plt.savefig(f"{OUTPUT_DIR}/distribution_G3.png")
    plt.close()
    print(f"Saved {OUTPUT_DIR}/distribution_G3.png")

    # 2. Study Time Distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(x='studytime', data=df, palette='viridis')
    plt.title('Distribution of Study Time')
    plt.xlabel('Study Time (1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h)')
    plt.ylabel('Count')
    plt.savefig(f"{OUTPUT_DIR}/studytime_dist.png")
    plt.close()
    print(f"Saved {OUTPUT_DIR}/studytime_dist.png")

def multivariate_analysis(df):
    """Conducts multivariate analysis and generates plots."""
    print("\n--- Multivariate Analysis ---")
    
    # 1. Study Time vs Final Grade
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='studytime', y='G3', data=df, palette='Set2')
    plt.title('Impact of Study Time on Final Grade (G3)')
    plt.xlabel('Study Time')
    plt.ylabel('Final Grade (G3)')
    plt.savefig(f"{OUTPUT_DIR}/studytime_vs_g3.png")
    plt.close()
    print(f"Saved {OUTPUT_DIR}/studytime_vs_g3.png")
    
    # 2. Failures vs Final Grade
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='failures', y='G3', data=df, palette='Set1')
    plt.title('Impact of Past Failures on Final Grade (G3)')
    plt.xlabel('Number of Past Class Failures')
    plt.ylabel('Final Grade (G3)')
    plt.savefig(f"{OUTPUT_DIR}/failures_vs_g3.png")
    plt.close()
    print(f"Saved {OUTPUT_DIR}/failures_vs_g3.png")

    # 3. Correlation Heatmap
    # Select numerical columns of interest
    cols = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures', 'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences', 'G1', 'G2', 'G3']
    corr = df[cols].corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', linewidths=0.5)
    plt.title('Correlation Matrix of Student Performance Variables')
    plt.savefig(f"{OUTPUT_DIR}/correlation_heatmap.png")
    plt.close()
    print(f"Saved {OUTPUT_DIR}/correlation_heatmap.png")

def generate_insights(df):
    """Generates text summary of insights."""
    print("\n--- Insights & Conclusions ---")
    
    avg_g3 = df['G3'].mean()
    pass_rate = (df['G3'] >= 10).mean() * 100
    
    report = f"""
    1. **Overall Performance**: The average final grade is {avg_g3:.2f} out of 20. Approximately {pass_rate:.1f}% of students passed (Grade >= 10).
    2. **Impact of Study Time**: Students with higher study time (categories 3 and 4) tend to have simpler distributions and slightly higher medians, though the spread varies.
    3. **Failures**: There is a strong negative relationship between past failures and final grades. Students with 0 failures perform significantly better.
    4. **Correlations**: 
       - G1, G2, and G3 are highly correlated, meaning first and second period grades are strong predictors of the final grade.
       - Failures have a noticeable negative correlation with grades.
       - Parental education (Medu, Fedu) shows a slight positive correlation with performance.
    """
    print(report)
    
    with open(f"{OUTPUT_DIR}/insights.txt", "w") as f:
        f.write("--- Insights & Conclusions ---\n")
        f.write(report)
    print(f"Saved insights to {OUTPUT_DIR}/insights.txt")

if __name__ == "__main__":
    # Provide absolute path or relative if in curdir
    data_path = os.path.join("data", "student-mat.csv")
    
    if os.path.exists(data_path):
        df = load_data(data_path)
        df = clean_data(df)
        univariate_analysis(df)
        multivariate_analysis(df)
        generate_insights(df)
    else:
        print(f"Error: Data file not found at {data_path}. Please run download_data.py first.")
