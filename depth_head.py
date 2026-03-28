import numpy as np
from cnn import Conv2D

class DepthHead:
    def __init__(self, channels, lr=0.001):
        self.conv = Conv2D(channels, 1, kernel_size=3, padding=1, lr=lr)

    def forward(self, x):
        self.raw_depth = self.conv.forward(x)
        self.depth = np.maximum(self.raw_depth, 1e-3)
        return self.depth

    def backward(self, dout):
        drelu = dout.copy()
        drelu[self.raw_depth <= 1e-3] = 0
        dout = self.conv.backward(drelu)
        return dout