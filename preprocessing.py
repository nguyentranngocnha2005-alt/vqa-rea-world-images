import re
import numpy as np
import pandas as pd


def normalize_answer(ans: str) -> str:
    """Chuan hoa nhan dap an: chuyen chu thuong, loai bo khoang trang thua."""
    s = str(ans).lower().strip()
    return " ".join(s.split())


def clean_question(q: str) -> str:
    """Lam sach cau hoi ngon ngu tu nhien."""
    s = str(q).lower().strip()
    s = re.sub(r"[^a-z0-9_\s\?]", " ", s)
    return " ".join(s.split())


def classify_question_group(q: str) -> str:
    """Phan nhom cau hoi VQA thanh 5 nhom: Spatial, Object ID, Counting, Color, Superlative."""
    s = str(q).lower()
    if any(k in s for k in ["how many", "count", "number of"]):
        return "Counting"
    if any(k in s for k in [
        "left", "right", "between", "under", "above", "below",
        "in front of", "behind", "next to", "near", "where", "side"
    ]):
        return "Spatial"
    if any(k in s for k in ["color", "colour", "white", "black", "red", "brown", "blue", "green"]):
        return "Color"
    if any(k in s for k in ["largest", "biggest", "smallest", "tallest", "most"]):
        return "Superlative"
    return "Object ID"


def extract_structural_features(df: pd.DataFrame) -> np.ndarray:
    """Trich xuat dac trung cau truc tu image_id va tu khoa ngu nghia cau hoi."""
    img_num = df["image_id"].astype(str).str.extract(r"(\d+)")[0].fillna("0").astype(float).values
    q_len = df["question"].astype(str).str.split().str.len().fillna(0).values
    is_cnt = df["question"].astype(str).str.lower().str.contains("how many|count").astype(float).values
    is_pos = df["question"].astype(str).str.lower().str.contains(
        "left|right|between|under|front|behind|above|below|next to"
    ).astype(float).values
    is_col = df["question"].astype(str).str.lower().str.contains("color|colour").astype(float).values
    return np.column_stack([img_num / 1500.0, q_len / 30.0, is_cnt, is_pos, is_col])
