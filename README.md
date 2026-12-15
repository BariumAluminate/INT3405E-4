# INT3405E-4

Dự án xây dựng quy trình tiền xử lý dữ liệu, tạo/chọn lọc đặc trưng và huấn luyện mô hình học máy cho bài toán phát hiện giao dịch gian lận (`is_fraud`).

## Cấu trúc thư mục

```text
.
├── catboost_info/               # Log quá trình huấn luyện CatBoost & TensorBoard events
├── catboost_result/             # Kết quả dự đoán (submission.csv) và ảnh điểm số của CatBoost
├── DataSolve/
│   ├── data/                    # Dữ liệu gốc (train.csv, test.csv, sample_submission.csv)
│   ├── output/
│   │   ├── feature_sets/        # Các phiên bản bộ đặc trưng (v1_raw .. v4_top20) & feature_sets.json
│   │   ├── preprocessors/       # Các bộ tiền xử lý (.pkl) theo từng phiên bản đặc trưng
│   │   ├── raw_fe/              # Dữ liệu sau bước feature engineering (train/val/test_fe.csv)
│   │   ├── reports/             # Báo cáo chất lượng dữ liệu, shift, tương quan, rò rỉ đặc trưng
│   │   ├── train.csv            # Tập huấn luyện đã xử lý
│   │   ├── validation.csv       # Tập kiểm định đã xử lý
│   │   ├── test_processed.csv   # Tập kiểm thử đã xử lý
│   │   ├── feature_list.txt     # Danh sách đặc trưng đang sử dụng
│   │   └── feature_list_raw.txt
│   ├── config.py                # Cấu hình đường dẫn và tham số xử lý dữ liệu
│   ├── data_analysis.ipynb      # Notebook khám phá dữ liệu (EDA)
│   ├── data_analysis.py         # Script phân tích dữ liệu
│   ├── preprocessing.py         # Tiền xử lý dữ liệu
│   ├── feature_engineering.py   # Tạo đặc trưng mới
│   ├── feature_selection.py     # Đánh giá và chọn lọc tập đặc trưng
│   ├── run_all.py               # Chạy toàn bộ pipeline xử lý dữ liệu
│   └── test_pipeline.py         # Kiểm thử pipeline dữ liệu
├── logistic_result/             # Kết quả dự đoán (submission.csv) và ảnh điểm số của Logistic Regression
├── model/
│   ├── catboost_wrapper.py      # Wrapper / cấu hình CatBoost
│   ├── decision_tree.py         # Mô hình cây quyết định
│   ├── compare_decision_tree_features.py
│   ├── evaluate_threshold.py    # Đánh giá ngưỡng phân lớp
│   └── logistic_regression.py   # Mô hình Hồi quy Logistic
├── plot/                        # Các biểu đồ phân phối đặc trưng và nhãn (is_fraud, amount_usd, ...)
├── duc.ipynb                    # Notebook thử nghiệm / huấn luyện / đánh giá mô hình
├── logreg_model_1.npz           # Tham số mô hình Logistic Regression đã lưu
├── train.csv
├── test.csv
├── sample_submission.csv
└── describe.txt
