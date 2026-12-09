# Ứng dụng Học máy trong Trả lời Câu hỏi Trực quan trên Ảnh Thực tế (VQA)

Kho mã nguồn và dữ liệu thực nghiệm cho bài tiểu luận học phần **Nhập môn Học máy** — Sinh viên **Nguyễn Trần Ngọc Nhã** (Lớp Sư phạm Tin học K46, MSSV: `4651130074`, GVHD: **TS. Lê Quang Hùng**).

## Cấu trúc thư mục

```text
├── data/
│   ├── data.csv              # Toàn bộ dữ liệu (12.468 cặp question, answer, image_id)
│   ├── data_train.csv        # Tập huấn luyện (6.795 mẫu)
│   └── data_eval.csv         # Tập kiểm thử (5.673 mẫu)
├── src/
│   └── run_experiments.py    # Chạy thực nghiệm & đánh giá Naïve Bayes, SVM, Random Forest, Cross-Attention
├── results/
│   └── benchmark_results.csv # Bảng tổng hợp kết quả đánh giá
└── requirements.txt          # Thư viện Python cần cài đặt
```

## Hướng dẫn chạy

```bash
pip install -r requirements.txt
python src/run_experiments.py
```
