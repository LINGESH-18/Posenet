from avgpool import GlobalAvgPool
from linear import Linear

class PoseHead:
    def __init__(self, channels, lr=0.001):
        self.gap = GlobalAvgPool()
        self.fc = Linear(channels, 6, lr=lr)

    def forward(self, x):
        x = self.gap.forward(x)
        x = self.fc.forward(x)
        return x

    def backward(self, dout):
        dout = self.fc.backward(dout)
        dout = self.gap.backward(dout)
        return dout