"""Giữ khả năng nạp joblib đã lưu trước khi khôi phục tên module gốc."""

import sys

from . import preprocessing

# Chỉ là bí danh khi unpickle; không giữ file tên cũ và không sửa model.
sys.modules.setdefault(f"{__name__}.tien_xu_ly_du_lieu", preprocessing)
