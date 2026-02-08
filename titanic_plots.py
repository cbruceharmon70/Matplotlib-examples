# titanic_plots.py, B. Harmon 2/8/2026 from effort 4/25/2022

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import sklearn
from sklearn.svm import SVC, LinearSVC
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, \
  cross_val_score, cross_val_predict, GridSearchCV, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, \
  accuracy_score, roc_curve, roc_auc_score

# START OF PART 1

df = sns.load_dataset('titanic')
print(df.head())
print(df.info())
print(df.describe())

# Data are missing for age, deck, embarked, embark_town
# Catagorical variables are embarked, class, deck
#   I am excluding binary variables 

fig,ax=plt.subplots(figsize=(10,6))
sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
plt.tight_layout()
plt.show()

print(df.groupby(['sex','pclass']).survived.mean().unstack())
# More men died than women
# First class was more likely to have survived

sns.set_style('whitegrid')
sns.countplot(x='survived',hue='sex',data=df)
plt.show()

sns.countplot(x='survived',hue='pclass',data=df)
plt.show()

df[['fare', 'age']].hist(bins=30, figsize=(10,6))
plt.tight_layout()
plt.show()

""" NO LONGER WORKS
sns.boxplot('pclass','age',data=df)   # 37, 29, 24 by inspection
plt.show()
"""

# START OF PART 2

df.drop('deck', axis=1, inplace=True)

def impute_age(cols):
    Age=cols[0]
    Pclass=cols[1]
    if pd.isnull(Age):
        if Pclass==1:
            return 37
        elif Pclass==2:
            return 29
        else:
            return 24
    else:
        return Age

df['age']=df[['age','pclass']].apply(impute_age, axis=1)
df.dropna(axis=0, inplace=True)
print(df.info())     # get counts of non-null values
sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
plt.tight_layout()
plt.show()

df_dum1=pd.get_dummies(df['sex'])
df_dum2=pd.get_dummies(df['embarked'])
df = pd.concat([df, df_dum1], axis=1).drop('sex', axis=1)
df = pd.concat([df, df_dum2], axis=1).drop('embarked', axis=1)

df.drop(['who','class','adult_male', 'embark_town',\
  'alive', 'alone'], axis=1, inplace=True)
print(df.head())

X = df.drop('survived', axis=1)
y = df['survived']

X_train,X_test,y_train,y_test = train_test_split(X, y,\
  test_size=0.2, random_state=51)

# START OF PART 3

print('*****Logistic Regression Classifier*****')
model_logr = LogisticRegression()

model_logr.get_params()
model_logr.set_params(max_iter=750)

model_logr.fit(X_train,y_train)
predictions=model_logr.predict(X_test)
print(classification_report(y_test,predictions))
print(round(accuracy_score(y_test,predictions),2))
print(confusion_matrix(y_test,predictions))

probs=model_logr.predict_proba(X_test)
print(probs[:5])
probs = probs[:,1]
print(probs[:5])
print("Roc Score: ", roc_auc_score(y_test, probs))

# ROC is receiver operating characteristic = TPR v. FPR
fpr, tpr, thresholds = roc_curve(y_test, probs)
plt.figure(figsize=(12,7))
plt.plot(fpr, tpr)
plt.plot([0,1], [0,1], 'r')
plt.axis([0,1,0,1])
plt.title('Logistic Regression Classifier')
plt.xlabel('False Positive Rate (Sensitvity)')
plt.ylabel('True Positive Rate (Recall)')
plt.grid()
plt.tight_layout()
plt.show()

print('*****Support Vector Classifier*****')
model_svm = SVC(kernel='linear', probability=True) # better than rbf
model_svm.fit(X_train,y_train)
SVCpredictions=model_svm.predict(X_test)
target_names=['Died','Survived']
print(classification_report(y_test,SVCpredictions,target_names=target_names))
print(accuracy_score(y_test,SVCpredictions))
print(confusion_matrix(y_test,SVCpredictions))
# y_pred=model_svm.predict(X_train)

SVC_probs=model_svm.predict_proba(X_test)
print(SVC_probs[:5])
SVC_probs = SVC_probs[:,1]
print(SVC_probs[:5])
print("Roc Score: ", roc_auc_score(y_test, SVC_probs))

fpr, tpr, thresholds = roc_curve(y_test, SVC_probs)
plt.figure(figsize=(12,7))
plt.plot(fpr, tpr)
plt.plot([0,1], [0,1], 'r')
plt.axis([0,1,0,1])
plt.title('SVC Classifier')
plt.xlabel('False Positive Rate (Sensitvity)')
plt.ylabel('True Positive Rate (Recall)')
plt.grid()
plt.tight_layout()
plt.show()

print('*****Stochastic Gradient Descent Classifier*****')
# X=X_train
# y=y_train
SGDmodel = SGDClassifier(max_iter=1000, loss="hinge")
print(SGDmodel.get_params())
SGDmodel.fit(X_train,y_train)
SGDmodel_predictions=SGDmodel.predict(X_test)
target_names=['Died','Survived']
print(classification_report(y_test,SGDmodel_predictions,target_names=target_names))
print(round(SGDmodel.score(X_test,y_test),2))

SGD_scores=cross_val_predict(SGDmodel,X_train,y_train,cv=3, method="decision_function")
print(SGD_scores[:5])
print("Roc Score: ", roc_auc_score(y_train,SGD_scores))
false_pos_rate, true_pos_rate, thresholds = roc_curve(y_train, SGD_scores)
plt.figure(figsize=(14,7))
plt.plot(false_pos_rate, true_pos_rate, linewidth=2)
plt.plot([0,1],[0,1], 'r', linewidth=4)
plt.axis([0,1,0,1])
plt.xlabel('False Positive Rate (Sensitvity)')
plt.ylabel('True Positive Rate (Recall)')
plt.show()

# START OF PART 4

svm_clf = Pipeline([("scaler", StandardScaler()),("linear_svc",SVC(probability=True)),])
svm_clf.fit(X_train,y_train)
stnd_svm_predictions = svm_clf.predict(X_test)
target_names=['Died','Survived']
print(classification_report(y_test,stnd_svm_predictions,target_names=target_names))
print(accuracy_score(y_test,stnd_svm_predictions))
print(confusion_matrix(y_test,stnd_svm_predictions))

svm_clf = Pipeline([("scaler", StandardScaler()),("linear_svc",SVC(probability=True)),])
svm_clf.get_params()
svc_param_grid = {'linear_svc__kernel': ['rbf'], 'linear_svc__gamma': [0.0001, 0.001, 0.01, 0.1, 1], 'linear_svc__C': [1,10,50,100,200,300]}
gs_svc = GridSearchCV(svm_clf, param_grid = svc_param_grid, cv = 10, scoring="accuracy")
gs_svc.fit(X_train,y_train)
print("Best score (CV score=%0.3f):" % gs_svc.best_score_)
print(gs_svc.best_params_)
print(gs_svc.best_estimator_)
best_svc = gs_svc.best_estimator_
best_svc_pred = best_svc.predict(X_test)
target_names=['Died','Survived']
print(classification_report(y_test,best_svc_pred,target_names=target_names))
print(accuracy_score(y_test,best_svc_pred))
print(confusion_matrix(y_test,best_svc_pred))

best_scores=best_svc.predict_proba(X_test)
print(best_scores[:5])
best_scores = best_scores[:,1]
print(best_scores[:5])
print("Roc Score: ", roc_auc_score(y_test,best_scores))
false_pos_rate, true_pos_rate, thresholds = roc_curve(y_test, best_scores)
plt.figure(figsize=(14,7))
plt.title("Roc Score:  " + str(round(roc_auc_score(y_test,best_scores),2)))
plt.plot(false_pos_rate, true_pos_rate, linewidth=2)
plt.plot([0,1],[0,1], 'r', linewidth=4)
plt.axis([0,1,0,1])
plt.xlabel('False Positive Rate (Sensitvity)')
plt.ylabel('True Positive Rate (Recall)')
plt.show()
