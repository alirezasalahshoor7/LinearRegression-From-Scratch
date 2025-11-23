import numpy as np

class LinearRegression:

    def __init__(self, learning_rate=0.01, max_iters=1000):
        # let's store some hyperparameters...
        self.learning_rate = learning_rate
        self.max_iter = max_iters
        # better storing weights and bias in class level then initialize them later
        self.n_samples = None
        self.n_features = None
        self.weights = None
        self.bias = None

    def fit(self,X_train,Y_train):
        # storing some useful parameters first
        self.n_features = X_train.shape[1]
        self.n_samples = X_train.shape[0]
        # initializing weights from a normal distribution and bias
        mean = 0
        std = 0.01
        self.weights = np.random.normal(mean,std,self.n_features)
        self.bias = 0
        # let's design the training loop
        for _ in range(self.max_iter):
            y_predicted = np.dot(X_train,self.weights) + self.bias
        # let's define derivatives of parameters with respect to loss MSE
            weights_derivative = (1/self.n_samples) * np.dot(X_train.T,(y_predicted-Y_train))
            bias_derivative = (1/self.n_samples) * np.sum(y_predicted-Y_train)
            # now let's apply the optimization step
            self.weights -= self.learning_rate * weights_derivative
            self.bias -= self.learning_rate * bias_derivative

    def predict(self,X_test):
        y_predicted = np.dot(X_test,self.weights)+self.bias
        return y_predicted




