import numpy as np


class Linear:
    def __init__(self, in_features, out_features, lr=0.01) -> None:
        limit = np.sqrt(6/(in_features+out_features))
        self.weights = np.random.uniform(-limit,
                                         limit, (in_features, out_features))
        self.bias = np.zeros(out_features)
        self.lr = lr

    def forward(self, x):
        self.x_shape = x.shape
        self.x_flat = x.reshape(x.shape[0], -1)
        return np.dot(self.x_flat, self.weights)+self.bias

    def backward(self, dout):
        dw = np.dot(self.x_flat.T, dout)
        db = np.sum(dout, axis=0)
        dx_flat = np.dot(dout, self.weights.T)
        self.weights -= self.lr*dw
        self.bias -= self.lr*db
        return dx_flat.reshape(self.x_shape)
