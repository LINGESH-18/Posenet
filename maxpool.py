import numpy as np
class MaxPooling:
    def __init__(self, size=2, stride=2) -> None:
        self.size = size
        self.stride = stride

    def forward(self, x):
        self.x = x
        N, C, H, W = x.shape
        out_h = (H - self.size) // self.stride + 1
        out_w = (W - self.size) // self.stride + 1

        out = np.zeros((N, C, out_h, out_w))
        self.max_mask = {}

        for i in range(out_h):
            for j in range(out_w):
                h_start, w_start = i * self.stride, j * self.stride
                x_slice = x[:, :, h_start:h_start+self.size, w_start:w_start+self.size]

                out[:, :, i, j] = np.max(x_slice, axis=(2, 3))

                mask = (x_slice == np.max(x_slice, axis=(2, 3), keepdims=True))
                self.max_mask[(i, j)] = mask

        return out

    def backward(self, dout):
        N, C, H, W = self.x.shape
        out_h = dout.shape[2]
        out_w = dout.shape[3]

        dx = np.zeros_like(self.x)

        for i in range(out_h):
            for j in range(out_w):
                h_start, w_start = i * self.stride, j * self.stride
                mask = self.max_mask[(i, j)]
                grad = dout[:, :, i, j][:, :, np.newaxis, np.newaxis]
                dx[:, :, h_start:h_start+self.size, w_start:w_start+self.size] += mask * grad

        return dx