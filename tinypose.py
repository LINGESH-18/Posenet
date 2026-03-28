import numpy as np
from cnn import Conv2D
from relu import ReLU
from maxpool import MaxPooling
from res import ResBlock
from avgpool import GlobalAvgPool
from linear import Linear

class TinyPoseNet:
    def __init__(self, lr=0.01):
        self.conv1 = Conv2D(in_channels=3, out_channels=16, kernel_size=3, padding=1, lr=lr)
        self.relu1 = ReLU()
        self.pool1 = MaxPooling(size=2, stride=2)

        self.res1 = ResBlock(channels=16, lr=lr)
        self.res2 = ResBlock(channels=16, lr=lr)

        self.gap = GlobalAvgPool()
        self.fc = Linear(in_features=16, out_features=6, lr=lr)  

    def forward(self, x):
        out = self.conv1.forward(x)     
        out = self.relu1.forward(out)
        out = self.pool1.forward(out)   

        out = self.res1.forward(out)
        out = self.res2.forward(out)

        out = self.gap.forward(out)     
        out = self.fc.forward(out)      
        return out

    def backward(self, dout):
        dout = self.fc.backward(dout)
        dout = self.gap.backward(dout)
        dout = self.res2.backward(dout)
        dout = self.res1.backward(dout)
        dout = self.pool1.backward(dout)
        dout = self.relu1.backward(dout)
        dout = self.conv1.backward(dout)
        return dout