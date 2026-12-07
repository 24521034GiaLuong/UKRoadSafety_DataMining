"""Chuẩn hóa tên artifacts mới; giữ nguyên tên biến và dữ liệu bên trong."""

_WORDS = (
    ("toi_uu_cay_quyet_dinh", "toiuucayquyetdinh"),
    ("precision_recall_fatal", "dochinhxacdobaophutuvong"),
    ("classification_report", "baocaophanloai"),
    ("feature_importance", "tamquantrongdactrung"),
    ("confusion_matrix", "matrannhamlan"),
    ("fatal_du_doan_sai", "tuvongdudoansai"),
    ("rung_ngau_nhien", "rungngaunhien"),
    ("cay_quyet_dinh", "cayquyetdinh"),
    ("fatal_precision", "dochinhxactuvong"),
    ("fatal_recall", "dobaophutuvong"),
    ("fatal_f1", "f1tuvong"),
    ("macro_f1", "f1trungbinh"),
    ("validation", "kiemdinh"),
    ("reference", "thamchieu"),
    ("baseline", "coso"),
    ("precision", "dochinhxac"),
    ("recall", "dobaophu"),
    ("fatal", "tuvong"),
    ("train", "huanluyen"),
    ("test", "kiemtra"),
)


def artifact_name(name: str) -> str:
    """Chuyển tên file được tạo động sang tiếng Việt viết liền, không dấu."""
    name = str(name).lower()
    for source, target in _WORDS:
        name = name.replace(source, target)
    return name.replace("_", "")
