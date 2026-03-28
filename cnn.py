import numpy as np

class Conv2D:
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, lr=0.01) -> None:
        self.stride = stride
        self.padding = padding
        self.kernel_size = kernel_size
        self.lr = lr
        self.weights = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * 0.01
        self.bias = np.zeros(out_channels)

    def forward(self, x):
        N, C, H, W = x.shape
        F, _, HH, WW = self.weights.shape
        
        self.x_padded = x
        if self.padding > 0:
            self.x_padded = np.pad(x, ((0, 0), (0, 0), (self.padding, self.padding),
                                       (self.padding, self.padding)), mode='constant')

        out_h = (H + 2 * self.padding - HH) // self.stride + 1
        out_w = (W + 2 * self.padding - WW) // self.stride + 1
        out = np.zeros((N, F, out_h, out_w))

        for i in range(out_h):
            for j in range(out_w):
                h_start, w_start = i * self.stride, j * self.stride
                x_slice = self.x_padded[:, :, h_start:h_start+HH, w_start:w_start+WW]

                for f in range(F):
                    out[:, f, i, j] = np.sum(x_slice * self.weights[f], axis=(1, 2, 3)) + self.bias[f]
        return out

    def backward(self, dout):
        N, F, out_h, out_w = dout.shape
        F, C, HH, WW = self.weights.shape
        
        d_weights = np.zeros_like(self.weights)
        d_bias = np.zeros_like(self.bias)
        dx_padded = np.zeros_like(self.x_padded)

        for i in range(out_h):
            for j in range(out_w):
                h_start, w_start = i * self.stride, j * self.stride
                x_slice = self.x_padded[:, :, h_start:h_start+HH, w_start:w_start+WW]

                for f in range(F):
                    grad_pixel = dout[:, f, i, j][:, np.newaxis, np.newaxis, np.newaxis]
                    
                    d_weights[f] += np.sum(x_slice * grad_pixel, axis=0)
                    d_bias[f] += np.sum(dout[:, f, i, j])
                    dx_padded[:, :, h_start:h_start+HH, w_start:w_start+WW] += self.weights[f] * grad_pixel
        
        self.weights -= self.lr * d_weights
        self.bias -= self.lr * d_bias
        
        if self.padding > 0:
            return dx_padded[:, :, self.padding:-self.padding, self.padding:-self.padding]
        return dx_padded

sample_input = np.random.randn(1, 3, 5, 5)
conv_layer = Conv2D(in_channels=3, out_channels=16, kernel_size=3, padding=1)

output = conv_layer.forward(sample_input)
dout = np.random.randn(*output.shape)
dx = conv_layer.backward(dout)

print(f"Input shape: {sample_input.shape}")
print(f"Output shape: {output.shape}")
print(f"Gradient w.r.t input shape: {dx.shape}")