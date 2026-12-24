"""KG6 – căn chỉnh ảnh mới về cùng góc với ảnh mốc bằng điểm mốc khuôn mặt."""

from __future__ import annotations

import cv2
import numpy as np

from tracking.landmarks import IDX, inter_ocular

# Bỏ phần viền hàm/má (dễ lệch theo biểu cảm, tóc) khi ước lượng: dùng toàn bộ 478 điểm
# nhưng RANSAC sẽ loại điểm lệch.


def estimate_transform(src_pts: np.ndarray, dst_pts: np.ndarray, full_affine: bool = False) -> np.ndarray:
    """Ma trận 2x3 đưa src_pts về dst_pts.

    Mặc định dùng biến đổi đồng dạng (xoay + dịch + phóng to đều) vì ổn định hơn với
    nhiễu điểm mốc; `full_affine=True` cho phép co giãn lệch và trượt.
    """
    src = np.asarray(src_pts, dtype=np.float64).reshape(-1, 1, 2)
    dst = np.asarray(dst_pts, dtype=np.float64).reshape(-1, 1, 2)
    if len(src) < 3 or len(src) != len(dst):
        raise ValueError("Cần ít nhất 3 điểm mốc để căn chỉnh")
    # RANSAC tính sai số trên ảnh đích. Giữ 3 px tại IOD 120 px của khuôn mẫu,
    # quy đổi theo IOD khi ảnh được thu nhỏ hoặc phóng lớn.
    tolerance = 3.0
    if len(dst) > IDX["eye_outer_l"]:
        iod = inter_ocular(dst.reshape(-1, 2))
        if not np.isfinite(iod) or iod <= 1e-6:
            raise ValueError("Không xác định được khoảng cách giữa hai mắt.")
        tolerance *= iod / 120.0
    fn = cv2.estimateAffine2D if full_affine else cv2.estimateAffinePartial2D
    m, _inliers = fn(src, dst, method=cv2.RANSAC, ransacReprojThreshold=tolerance, maxIters=2000, confidence=0.995)
    if m is None or not np.isfinite(m).all() or abs(np.linalg.det(m[:, :2])) <= 1e-12:
        raise RuntimeError("Không ước lượng được phép biến đổi giữa hai ảnh")
    return m


def apply_points(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    return pts @ m[:, :2].T + m[:, 2]


def apply_boxes(m: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Biến đổi các box [x1,y1,x2,y2]: biến đổi 4 góc rồi lấy box bao."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(boxes) == 0:
        return boxes
    x1, y1, x2, y2 = boxes.T
    corners = np.stack([np.c_[x1, y1], np.c_[x2, y1], np.c_[x2, y2], np.c_[x1, y2]], axis=1)  # (n,4,2)
    t = apply_points(m, corners.reshape(-1, 2)).reshape(-1, 4, 2)
    return np.c_[t[:, :, 0].min(1), t[:, :, 1].min(1), t[:, :, 0].max(1), t[:, :, 1].max(1)]


def warp_image(image: np.ndarray, m: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    """Ảnh mới sau khi căn chỉnh, cùng kích thước ảnh mốc (dùng để hiển thị so sánh)."""
    return cv2.warpAffine(image, m, size_wh, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def landmark_error(m: np.ndarray, src_pts: np.ndarray, dst_pts: np.ndarray) -> float:
    """Sai số trung bình (pixel) giữa điểm mốc sau căn chỉnh và điểm mốc ảnh mốc."""
    return float(np.linalg.norm(apply_points(m, src_pts) - np.asarray(dst_pts), axis=1).mean())
