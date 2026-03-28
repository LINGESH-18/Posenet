import numpy as np

def create_pixel_grid(H, W):
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    ones = np.ones_like(u)
    grid = np.stack([u, v, ones], axis=0)   # (3, H, W)
    return grid

def backproject(depth, K_inv):
    H, W = depth.shape
    grid = create_pixel_grid(H, W).reshape(3, -1)   # (3, H*W)
    cam_points = K_inv @ grid                        # (3, H*W)
    cam_points = cam_points * depth.reshape(1, -1)  # scale by depth
    return cam_points

def euler_to_rotation(rx, ry, rz):
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    Rx = np.array([[1, 0, 0],
                   [0, cx, -sx],
                   [0, sx, cx]])

    Ry = np.array([[cy, 0, sy],
                   [0, 1, 0],
                   [-sy, 0, cy]])

    Rz = np.array([[cz, -sz, 0],
                   [sz,  cz, 0],
                   [0,   0,  1]])

    return Rz @ Ry @ Rx

def transform_points(cam_points, pose_vec):
    rx, ry, rz, tx, ty, tz = pose_vec
    R = euler_to_rotation(rx, ry, rz)
    t = np.array([[tx], [ty], [tz]])
    return R @ cam_points + t

def project(points_3d, K):
    proj = K @ points_3d
    proj[:2] /= proj[2:3] + 1e-8
    return proj[:2]   # (2, H*W)

def warp_image(target_img, projected_pixels, H, W):
    C = target_img.shape[0]
    warped = np.zeros((C, H, W))

    coords = projected_pixels.reshape(2, H, W)
    u = np.round(coords[0]).astype(int)
    v = np.round(coords[1]).astype(int)

    valid = (u >= 0) & (u < W) & (v >= 0) & (v < H)

    for c in range(C):
        warped[c, valid] = target_img[c, v[valid], u[valid]]

    return warped

def reconstruct_view(source_depth, pose_vec, target_img, K):
    H, W = source_depth.shape
    K_inv = np.linalg.inv(K)

    cam_points = backproject(source_depth, K_inv)
    moved_points = transform_points(cam_points, pose_vec)
    projected_pixels = project(moved_points, K)

    warped = warp_image(target_img, projected_pixels, H, W)
    return warped