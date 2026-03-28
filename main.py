import logging
import csv
import numpy as np
from tiny_bridgenet import TinyBridgeNet
from bridgemath import reconstruct_view
from mse_loss import MSELoss

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler("training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

x = np.random.randn(1, 3, 32, 32)
pose_target = np.random.randn(1, 6)
target_img = np.random.randn(3, 16, 16)
K = np.array([
    [50, 0, 8],
    [0, 50, 8],
    [0,  0, 1]
])

model = TinyBridgeNet(lr=0.001)
pose_loss_fn = MSELoss()
epochs = 100

with open("train_logs.csv", "w", newline="") as csv_file:
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["epoch", "pose_loss", "recon_loss", "depth_mean", "pose_mean"])

    for epoch in range(epochs):
        depth, pose = model.forward(x)
        
        pose_loss = pose_loss_fn.forward(pose, pose_target)
        dpose = pose_loss_fn.backward()
        model.backward_pose_only(dpose)

        depth_map = depth[0, 0]
        pose_vec = pose[0]
        
        recon = reconstruct_view(depth_map, pose_vec, target_img, K)
        recon_loss = np.mean((recon - target_img) ** 2)
        
        depth_mean = np.mean(depth_map)
        pose_mean = np.mean(pose_vec)

        logger.info(
            f"Epoch {epoch+1}/{epochs} | "
            f"Pose Loss: {pose_loss:.6f} | "
            f"Recon Loss: {recon_loss:.6f} | "
            f"Depth Mean: {depth_mean:.6f}"
        )

        csv_writer.writerow([epoch + 1, pose_loss, recon_loss, depth_mean, pose_mean])

logger.info("Training done. Logs saved.")