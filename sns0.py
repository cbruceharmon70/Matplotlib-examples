# sns0.py, B. Harmon 8/19/2022, 11/12/2025
# Penguin dataset is akin to iris
# Illustrates simple heatmap of the correlation matrix

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = sns.load_dataset('penguins')

print(df.head(5))
print(df.shape)      # 344 by 7

# Keep only numeric columns (int, float, etc.) for corr()
df = df.select_dtypes(include=[np.number])

print(df.head(5))
print(df.shape)      # 344 by 4

# Compute correlation matrix
corr = df.corr()

# Create a mask for the upper triangle
mask = np.triu(np.ones_like(corr, dtype=bool))

# Plot heatmap with mask
sns.heatmap(corr, mask=mask, vmin=-1, annot=True, cmap='viridis')
plt.tight_layout()
plt.show()
