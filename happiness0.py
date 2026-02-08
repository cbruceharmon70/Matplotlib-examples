# happiness0.py, B. Harmon 2/8/2026 from 6/4/2020 effort
# https://worldhappiness.report/ed/2019/  copied to Happiness.csv
# Statistical analyses plus visualizations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import statsmodels.api as sm
from scipy.stats import skew, kurtosis, shapiro, ttest_ind

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor

cols = ['rating','country','score','GDP_cap','social_spt','healthy',
  'freedom','generosity']

df = pd.read_csv('Happiness.csv', names=cols, header=0)
print(df.head(8))
print(df.describe())      # mean, sd = 5.407, 1.113
print(df.info())          # 156 rows (non-null)

fig,ax=plt.subplots(figsize=(12,7))
sns.heatmap(df.drop(['country'],axis=1).corr(), vmin=-1, annot=True, cmap='coolwarm')
plt.show()
sns.pairplot(df)
plt.show()

# skewness > 0 means more weight in left tail of distribution, here 0.0113
print('Skewness of score = {:.4f}'.format(skew(df.score)))
# kurtosis near 3 means distribution nearly normal, here 2.3727
print('Kurtosis of score = {:.4f}'.format(kurtosis(df.score, fisher=False)))

# Shapiro-Wilk test for normality. H0 means normal dist. Reject for p-value < 0.05
# 0.987 and 0.163 -> do not reject, thus normally dist.
print('Shapiro-Wilk test statistic and p-value are ', shapiro(df.score))

fig,ax=plt.subplots(figsize=(12,7))
sns.distplot(df.score, bins=10)
plt.grid()
plt.show()

sm.qqplot(df.score)                 # Q-Q plot to compare df.score to normal
plt.show()

df2 = df.drop(['country', 'rating', 'score'], axis=1)
cols.remove('country')
cols.remove('rating')
cols.remove('score')
print(cols)
scaler = StandardScaler()
dfs = pd.DataFrame(scaler.fit_transform(df2.to_numpy()))
dfs.columns=cols
print(dfs.head(8))

# Consider two random samples of 31 rows each, taken from df
# H0 means same mean values. Reject if p-value < 0.05. Here we do not reject. 
df31a = df.sample(n=31, random_state=51)
df31b = df.sample(n=31, random_state=32)
print('Students t test statistic and p-value are:\n',
  ttest_ind(df31a.score, df31b.score))                      # -0.8147, 0.4185
print('The means are: {:.3f}, {:.3f}'.format(
  df31b.score.mean(), df31a.score.mean()))                   # 5.531,  5.307

X = dfs
y = df['score']
X_train,X_test,y_train,y_test = train_test_split(X,y, test_size=0.2, random_state=51)
model=LinearRegression()
model.fit(X_train,y_train)
print('LinearRegression model coefficients are:')
print(model.coef_)
print('Model intercept is {:.3f}'.format(model.intercept_))  # 5.449
y_pred=model.predict(X_test)
mse=mean_squared_error(y_pred, y_test)
print('RMSE is {:.4f}.'.format(np.sqrt(mse)))                # 0.6775 vs. mean of 5.407
r2 = r2_score(y_pred, y_test)
print('R^2  is {:.4f}.'.format(r2))                          # 0.6083
n = len(X_test)
p = len(cols)
adj_r2 = 1 - (1 - r2)*(n - 1)/(n - p - 1)
print('n, p, adj_r2 = {:2d}, {:1d}, {:.4f}.'.format(n, p, adj_r2))   # 32, 5, 0.5330

tree_model=DecisionTreeRegressor(max_depth=2)
tree_model.fit(X_train,y_train)
y_pred=tree_model.predict(X_test)
mse=mean_squared_error(y_pred, y_test)
print('DecisionTreeRegressor model metrics follow')
print('RMSE is {:.4f}.'.format(np.sqrt(mse)))                # 0.6562 vs. mean of 5.407    
