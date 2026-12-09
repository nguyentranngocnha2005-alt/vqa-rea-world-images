# Ứng dụng Học máy trong Trả lời Câu hỏi Trực quan trên Ảnh Thực tế (VQA)

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E.svg)](https://scikit-learn.org/)

Kho mã nguồn, dữ liệu thực nghiệm và giao diện minh họa cho báo cáo tiểu luận học phần **Nhập môn Học máy**.

- **Đề tài:** *Ứng dụng học máy trong bài Trả lời câu hỏi trực quan trên ảnh thực tế*
- **Sinh viên thực hiện:** Nguyễn Trần Ngọc Nhã
- **Lớp:** Sư phạm Tin học K46 — **MSSV:** `4651130074`
- **Đơn vị:** Khoa Sư phạm, Trường Đại học Quy Nhơn
- **Giảng viên hướng dẫn:** TS. Lê Quang Hùng

---

## 1. Giới thiệu bài toán

Bài toán **Trả lời câu hỏi trực quan (Visual Question Answering – VQA)** yêu cầu hệ thống tiếp nhận đồng thời một hình ảnh thực tế $I$ và một câu hỏi ngôn ngữ tự nhiên $Q$ để dự đoán nhãn đáp án chính xác $a \in \mathcal{A}$. Kho lưu trữ triển khai và đối sánh 4 nhóm thuật toán:

1. **Naïve Bayes (`MultinomialNB`):** Mô hình cơ sở dựa trên xác suất hậu nghiệm và làm trơn Laplace.
2. **Support Vector Machine (`LinearSVC`):** Phân tách siêu phẳng lề cực đại trên không gian đặc trưng kết hợp.
3. **Random Forest (`RandomForestClassifier`):** Mô hình tổ hợp cây quyết định (Bagging & biểu quyết đa số).
4. **Deep Learning (`MultimodalCrossAttentionVQA`):** Mạng học sâu đa phương thức kết hợp **Cross-Attention**, tối ưu bằng hàm mất mát **Cross-Entropy** và bộ tối ưu **AdamW**.

---

## 2. Cấu trúc kho lưu trữ

```text
vqa-real-world-images-qnu/
├── data/
│   ├── data.csv                      # Toàn bộ dữ liệu (12.468 cặp question, answer, image_id)
│   ├── data_train.csv                # Tập huấn luyện (6.795 mẫu, 54,5%)
│   └── data_eval.csv                 # Tập kiểm thử độc lập (5.673 mẫu, 45,5%)
├── src/
│   ├── preprocessing.py              # Tiền xử lý văn bản, chuẩn hóa đáp án, phân nhóm câu hỏi & trích xuất đặc trưng
│   ├── models.py                     # Kiến trúc mạng MultimodalCrossAttentionVQA (PyTorch)
│   └── train_and_eval.py             # Kịch bản huấn luyện, đánh giá & xuất báo cáo kết quả tự động
├── notebooks/
│   └── 01_EDA_and_Experiments.ipynb  # Jupyter Notebook khám phá dữ liệu và chạy thực nghiệm trực tiếp
├── results/
│   ├── benchmark_results.csv         # Bảng tổng hợp các chỉ số đánh giá
│   ├── sample_predictions_eval.csv   # Đối chiếu 200 mẫu dự đoán chi tiết trên tập kiểm thử
│   └── figures/
│       ├── eda_dataset_overview.png  # Biểu đồ phân bố 5 nhóm câu hỏi và Top 12 nhãn đáp án
│       └── model_comparison.png      # Biểu đồ so sánh hiệu năng 4 mô hình trên tập kiểm thử
├── web/
│   └── index.html                    # Giao diện Web minh họa tương tác VQA
├── .gitignore                        # Cấu hình loại trừ file tạm Python/Jupyter
├── requirements.txt                  # Danh sách thư viện Python cần thiết
└── README.md                         # Tài liệu hướng dẫn chi tiết
```

---

## 3. Phân tích tập dữ liệu

Tập dữ liệu gồm **12.468** cặp câu hỏi – đáp án gắn với mã ảnh thực tế (`image1` đến `image1449`), chia thành tập huấn luyện (`data_train.csv`: **6.795** mẫu) và tập kiểm thử (`data_eval.csv`: **5.673** mẫu).

| Thành phần dữ liệu | Số lượng cặp QA | Tỷ lệ (%) | Vai trò |
| :--- | :---: | :---: | :--- |
| **Tập huấn luyện (`data_train.csv`)** | 6.795 | 54,5% | Xây dựng từ điển, trích xuất đặc trưng và huấn luyện mô hình |
| **Tập kiểm thử (`data_eval.csv`)** | 5.673 | 45,5% | Đánh giá khả năng tổng quát hóa độc lập |
| **Tổng cộng (`data.csv`)** | **12.468** | **100%** | Toàn bộ dữ liệu VQA trên ảnh thực tế |

![Phân bố dữ liệu VQA](results/figures/eda_dataset_overview.png)

> **Lưu ý về dữ liệu thực nghiệm:** Các tệp CSV trong `data/` lưu trữ văn bản câu hỏi (`question`), nhãn đáp án (`answer`) và mã tham chiếu ảnh (`image_id`), không đính kèm tệp ảnh thô hay ma trận đặc trưng CNN/ViT tách sẵn. Kịch bản trong `src/` sử dụng đặc trưng văn bản (TF-IDF / Embedding) kết hợp đặc trưng cấu trúc từ `image_id` và từ khóa ngữ nghĩa để đảm bảo tính tái lập 100% chỉ với các tệp dữ liệu được cung cấp.

---

## 4. Kết quả thực nghiệm trên tập kiểm thử (`5.673` mẫu)

| Mô hình | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | Spatial (%) | Object ID (%) | Counting (%) | Color (%) | Superlative (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naïve Bayes** | 27,59 | 21,89 | 27,59 | 18,71 | 17,56 | 37,54 | **38,19** | 12,17 | 7,08 |
| **SVM (LinearSVC)** | 28,75 | 25,02 | 28,75 | **25,80** | 18,49 | 42,68 | 33,56 | 24,52 | 8,85 |
| **Random Forest** | 26,86 | 22,48 | 26,86 | 20,07 | 18,61 | 37,02 | 33,33 | 17,04 | 7,08 |
| **Deep Learning (Cross-Attention)** | **30,16** | **25,46** | **30,16** | 25,45 | **20,29** | **44,18** | 34,35 | **24,70** | **12,39** |

![So sánh hiệu năng mô hình](results/figures/model_comparison.png)

---

## 5. Hướng dẫn cài đặt và chạy thực nghiệm

1. **Cài đặt thư viện:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Chạy huấn luyện và xuất kết quả đánh giá:**
   ```bash
   python src/train_and_eval.py
   ```
3. **Xem giao diện Web minh họa:**
   Mở tệp `web/index.html` trực tiếp trên trình duyệt web.
