# \brucedu\py_conda_venvs\venv1\anscombe4.py, B. Harmon 7/2/2020
# Anscombe's quartet

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

dfa = sns.load_dataset('anscombe')
print(dfa.head(44))
print(dfa.info())
df1=dfa.iloc[0:11]
df2=dfa.iloc[11:22]
df3=dfa.iloc[22:33]
df4=dfa.iloc[33:44]

xr=np.linspace(0,20,101)
yr=3 + 0.5*xr            # regression line

fig,ax=plt.subplots(2,2, figsize=(13,6), sharex=True)
ax[0,0].scatter(df1['x'], df1['y'], color='blue')
ax[0,0].plot(xr,yr, color='red')
ax[0,0].grid()

ax[0,1].scatter(df2['x'], df2['y'], color='blue')
ax[0,1].plot(xr,yr, color='red')
ax[0,1].grid()

ax[1,0].scatter(df3['x'], df3['y'], color='blue')
ax[1,0].plot(xr,yr, color='red')
ax[1,0].grid()

ax[1,1].scatter(df4['x'], df4['y'], color='blue')
ax[1,1].plot(xr,yr, color='red')
ax[1,1].grid()
plt.tight_layout()
plt.show()
