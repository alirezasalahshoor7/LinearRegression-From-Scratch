from sklearn.model_selection import train_test_split
from sklearn import datasets
from LinearRegression import LinearRegression
import matplotlib.pyplot as plt

features,labels=datasets.make_regression(n_samples=200,n_features=1,noise=25,random_state=1)
features_train,features_test,labels_train,labels_test=train_test_split(features,labels,test_size=0.2,random_state=2)

model = LinearRegression(learning_rate=0.01, max_iters=2000)
model.fit(features_train,labels_train)

predictions=model.predict(features_test)

plt.scatter(features_train,labels_train)
plt.plot(features_test,predictions,color='red', linewidth=2)
plt.show()

