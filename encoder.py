from cnn import Conv2D
from relu import ReLU
from maxpool import MaxPooling
from res import ResBlock

class Encoder:
    def __init__(self, lr=0.001):
        self.conv1 = Conv2D(3, 16, 3, padding=1, lr=lr)
        self.relu1 = ReLU()
        self.pool1 = MaxPooling(size=2, stride=2)
        self.res1 = ResBlock(16, lr=lr)

    def forward(self, x):
        x = self.conv1.forward(x)
        x = self.relu1.forward(x)
        x = self.pool1.forward(x)
        x = self.res1.forward(x)
        return x

    def backward(self, dout):
        dout = self.res1.backward(dout)
        dout = self.pool1.backward(dout)
        dout = self.relu1.backward(dout)
        dout = self.conv1.backward(dout)
        return dout