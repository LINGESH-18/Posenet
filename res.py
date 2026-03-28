from cnn import  Conv2D
from relu import ReLU

class ResBlock:
    def __init__(self, channels, lr=0.01):
        self.conv1 = Conv2D(channels, channels, kernel_size=3, padding=1, lr=lr)
        self.relu1 = ReLU()
        self.conv2 = Conv2D(channels, channels, kernel_size=3, padding=1, lr=lr)
        self.relu2 = ReLU()

    def forward(self, x):
        self.x_input = x
        out = self.conv1.forward(x)
        out = self.relu1.forward(out)
        out = self.conv2.forward(out)
        out = out + x
        self.out_before_relu = out
        out = self.relu2.forward(out)
        return out

    def backward(self, dout):
        dout = self.relu2.backward(dout)

        d_identity = dout
        d_main = self.conv2.backward(dout)
        d_main = self.relu1.backward(d_main)
        d_main = self.conv1.backward(d_main)

        return d_main + d_identity