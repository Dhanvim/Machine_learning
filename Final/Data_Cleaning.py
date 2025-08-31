# -*- coding: utf-8 -*-
import pandas as pd


df = pd.read_csv('/Users/dhanvi/work/Intro_ML/Final/ML_Final_Data - Sheet1.csv')

# Clean column names (strip spaces and line breaks, replace with underscores)
df.columns = df.columns.str.replace(r'\s+', '_', regex=True).str.strip()

# Display the first few rows (optional)
print(df.head())

# Export the cleaned DataFrame to CSV
output_path = 'cleaned_business_lending_data.csv'
df.to_csv(output_path, index=False)

print(f"Cleaned CSV exported to: {output_path}")
