# INT3405E-4 — Phát hiện giao dịch gian lận (`is_fraud`)

Kho mã nguồn và quy trình thực nghiệm hoàn chỉnh cho bài toán phân loại nhị phân phát hiện giao dịch gian lận trên dữ liệu giao dịch tài chính, phục vụ học phần **INT3405E-4**.

## Cấu trúc thư mục

```text
.
├── catboost_info/               # Nhật ký huấn luyện CatBoost, log lỗi (learn/test) & TensorBoard events
├── catboost_result/             # Kết quả nộp bài (submission.csv) và ảnh điểm số (kaggle_point.png) của CatBoost
├── DataSolve/
│   ├── data/                    # Dữ liệu đầu vào của phân hệ xử lý (train.csv, test.csv, sample_submission.csv)
│   ├── output/
│   │   ├── feature_sets/        # Các bộ đặc trưng (v1_raw .. v4_top20) và feature_sets.json
│   │   ├── preprocessors/       # Bộ tiền xử lý (.pkl) tương ứng với từng phiên bản đặc trưng
│   │   ├── raw_fe/              # Dữ liệu sau bước feature engineering (train/validation/test_fe.csv)
│   │   ├── reports/             # Báo cáo chất lượng dữ liệu, shift, ablation, tương quan, rò rỉ đặc trưng
│   │   ├── train.csv            # Tập huấn luyện đã qua xử lý
│   │   ├── validation.csv       # Tập kiểm định đã qua xử lý
│   │   ├── test_processed.csv   # Tập kiểm thử đã qua xử lý
│   │   ├── feature_list.txt     # Danh sách đặc trưng đang sử dụng
│   │   └── feature_list_raw.txt # Danh sách đặc trưng thô
│   ├── config.py                # Cấu hình đường dẫn, tham số xử lý và chia dữ liệu
│   ├── data_analysis.ipynb      # Notebook khám phá dữ liệu (EDA)
│   ├── data_analysis.py         # Script phân tích khám phá dữ liệu
│   ├── feature_engineering.py   # Tạo đặc trưng mới từ dữ liệu gốc
│   ├── feature_selection.py     # Đánh giá và chọn lọc các tập đặc trưng
│   ├── preprocessing.py         # Làm sạch và chuẩn hóa dữ liệu
│   ├── README.md                # Tài liệu hướng dẫn chi tiết cho phân hệ DataSolve
│   ├── requirements.txt         # Danh sách phụ thuộc riêng cho DataSolve
│   ├── run_all.py               # Thực thi toàn bộ pipeline xử lý dữ liệu
│   └── test_pipeline.py         # Kiểm thử tự động cho pipeline dữ liệu
├── lightgbm_result/             # Kết quả nộp bài (submission.csv) và ảnh kết quả (Submission.png) của LightGBM
├── logistic_result/             # Kết quả nộp bài (submission.csv) và ảnh điểm số (kaggle_point.png) của Logistic Regression
├── model/
│   ├── catboost_wrapper.py      # Bộ bao / huấn luyện mô hình CatBoost
│   ├── compare_decision_tree_features.py # So sánh hiệu năng cây quyết định trên các tập đặc trưng
│   ├── decision_tree.py         # Mô hình cây quyết định
│   ├── evaluate_threshold.py    # Đánh giá và tối ưu ngưỡng quyết định phân lớp
│   ├── lightgbm_model.py        # Mô hình tăng cường gradient LightGBM
│   └── logistic_regression.py   # Mô hình Hồi quy Logistic
├── plot/                        # Biểu đồ phân phối nhãn (is_fraud.png) và các đặc trưng giao dịch/hành vi
├── describe.txt                 # Mô tả bài toán và các trường dữ liệu
├── duc.ipynb                    # Notebook thử nghiệm, huấn luyện và đối chiếu mô hình
├── logreg_model_1.npz           # Trọng số / tham số đã lưu của mô hình Hồi quy Logistic
├── requirements.txt             # Danh sách thư viện phụ thuộc ở thư mục gốc
├── sample_submission.csv        # Mẫu tệp nộp bài
├── test.csv                     # Tập dữ liệu kiểm thử gốc
└── train.csv                    # Tập dữ liệu huấn luyện gốc
```

## Hướng dẫn chạy lại quy trình

1. **Thiết lập môi trường:**
   Tạo môi trường ảo (khuyến nghị Python 3.10–3.12 để đảm bảo tương thích tốt với `catboost` và `lightgbm`) rồi cài đặt các thư viện cần thiết:

   ```bash
   pip install -r requirements.txt
   pip install -r DataSolve/requirements.txt
   ```

2. **Chạy pipeline xử lý & chọn lọc đặc trưng (`DataSolve/`):**

   ```bash
   python DataSolve/run_all.py
   pytest DataSolve/test_pipeline.py
   ```

   Kết quả sau xử lý, các phiên bản đặc trưng (`v1_raw` đến `v4_top20`) và báo cáo đánh giá (`data_quality.json`, `distribution_shift.csv`, `fe_ablation.csv`, `fs_set_scores.csv`, `leakage_single_feature_auc.csv`, ...) sẽ được xuất ra tại `DataSolve/output/`.

3. **Huấn luyện, đánh giá ngưỡng và xuất dự đoán (`model/`, `duc.ipynb`):**

   * Chạy các mô hình trong thư mục `model/` (`logistic_regression.py`, `decision_tree.py`, `compare_decision_tree_features.py`, `lightgbm_model.py`, `catboost_wrapper.py`) và tối ưu ngưỡng phân lớp bằng `model/evaluate_threshold.py` (hoặc thực thi trực tiếp trong `duc.ipynb`).
   * Tệp kết quả đầu ra được lưu tương ứng tại `logistic_result/submission.csv`, `lightgbm_result/submission.csv` và `catboost_result/submission.csv`.

## Thành viên nhóm

* **Nguyễn Minh Đức**
* **Ninh Ngọc Hưng**
* **Nguyễn Tiến Dũng**
