import numpy as np
class GlobalAvgPool:
    def forward(self, x):
        self.x_shape = x.shape
        return np.mean(x, axis=(2, 3), keepdims=True)

    def backward(self, dout):
        N, C, H, W = self.x_shape
        return np.ones(self.x_shape) * dout / (H * W)