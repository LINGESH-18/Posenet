from tinypose import TinyPoseNet
import numpy as np
from mse_loss import MSELoss

x = np.random.randn(2, 3, 32, 32)
target_pose = np.random.randn(2, 6)

model = TinyPoseNet(lr=0.001)
loss_fn = MSELoss()

epochs = 10
loss_logs = []

for epoch in range(epochs):
    pred = model.forward(x)
    loss = loss_fn.forward(pred, target_pose)
    dout = loss_fn.backward()
    model.backward(dout)

    loss_logs.append(loss)

    print(f"Epoch {epoch+1}/{epochs}, Loss: {loss:.6f}")

print("Training complete.")
print("Final loss:", loss_logs[-1])