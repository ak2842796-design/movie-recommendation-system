import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
import seaborn as sns
import matplotlib.pyplot as plt



#load data fram
data=load_breast_cancer()
print(data)
#data manupulation
print(type(data))
#key data set
print(data.keys())
#cancer hai malignant or bening
print(data['target'])
#tagget value ka name
print(data['target_names'])
#discription data
print("\n description of data",data['DESCR'])
print("\nname of feature",data['feature_names'])
print("location/path of data file",data['filename'])
#create dataframe
cancer = pd.DataFrame(
    np.c_[data['data'], data['target']],
    columns=np.append(data['feature_names'], ['target'])
)

cancer.to_csv("breast_cancer_dataframe.csv", index=False)
print("CSV file saved successfully.")

print("\nHead")
print(cancer.head(6))

print("\nTail")
print(cancer.tail(6))

print("\nInfo")
cancer.info()

print("\nnumerical distribution of data")
print(cancer.describe())

print("\n null value check")
print(cancer.isnull().sum())

sns.pairplot(
    cancer[
        ['mean radius', 'mean texture', 'mean perimeter', 'target']
    ],
    hue='target'
)
plt.savefig("graph1.png")

plt.show()


sns.countplot(x='target', data=cancer)
plt.show()

plt.figure(figsize=(10,5))
sns.histplot(cancer['mean radius'], bins=30, kde=True)
plt.show()
plt.figure(figsize=(8,5))
sns.violinplot(x='target', y='mean radius', data=cancer)
plt.show()
plt.figure(figsize=(16,9))
sns.heatmap(cancer)
plt.show()
#correlation dataframe
print("\n create second dataframe by droping target")
cancerdf=cancer.drop(['target'],axis=1)
print("the shape of cancer is:",cancerdf.shape)
#visualize correlation barplot
plt.figure(figsize=(16,5))


corr = cancerdf.corrwith(cancer['target'])

ax = sns.barplot(
    x=corr.index,
    y=corr.values
)

ax.tick_params(axis='x', labelrotation=90)

plt.show()