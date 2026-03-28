from encoder import Encoder
from posehead import PoseHead
from depth_head import DepthHead

class TinyBridgeNet:
    def __init__(self, lr=0.001):
        self.encoder = Encoder(lr=lr)
        self.pose_head = PoseHead(channels=16, lr=lr)
        self.depth_head = DepthHead(channels=16, lr=lr)

    def forward(self, x):
        self.features = self.encoder.forward(x)
        self.depth = self.depth_head.forward(self.features)
        self.pose = self.pose_head.forward(self.features)
        return self.depth, self.pose

    def backward_pose_only(self, dpose):
        dfeat_from_pose = self.pose_head.backward(dpose)
        self.encoder.backward(dfeat_from_pose)

    def backward_both(self, ddepth, dpose):
        dfeat_from_depth = self.depth_head.backward(ddepth)
        dfeat_from_pose = self.pose_head.backward(dpose)
        dfeat_total = dfeat_from_depth + dfeat_from_pose
        self.encoder.backward(dfeat_total)