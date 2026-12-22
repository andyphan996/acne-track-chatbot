"""Module theo dõi diễn tiến (KG6, KG7) – phụ trách: Khang.

Luồng: điểm mốc khuôn mặt -> căn chỉnh ảnh mới về ảnh mốc -> chia 5 vùng ->
ghép cặp tổn thương (Hungarian) -> đo mức đỏ (a* trong Lab) -> luật 4 trạng thái.
"""

import console_utf8  # noqa: F401  (in tiếng Việt trên console Windows)
from tracking.compare import compare

__all__ = ["compare"]
