import numpy as np

class LogisticRegression:
    def __init__(self, lr=0.001, n_iters = 1000):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = None
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        for _ in range(self.n_iters):
            linear_result = np.dot(X, self.weights) + self.bias
            y_pred = self.sigmoid(linear_result)
            dw = (1/n_samples) * np.dot(X.T, (y_pred - y))
            db = (1/n_samples) * np.sum(y_pred - y)
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
        
    def predict(self, X):
        linear_result = np.dot(X, self.weights) + self.bias
        y_pred = self.sigmoid(linear_result)
        y_classes = np.array([1 if i > 0.5 else 0 for i in y_pred])
        return y_classes
    
    def sigmoid(self, linear_result):
            return np.where(linear_result >= 0, 
                    1 / (1 + np.exp(-linear_result)), 
                    np.exp(linear_result) / (1 + np.exp(linear_result)))