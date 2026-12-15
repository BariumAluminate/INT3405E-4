# INT3405E-4

Repository mã nguồn và tài liệu thực nghiệm cho bài toán phân loại nhị phân giao dịch (`is_fraud`) trong học phần/dự án **INT3405E-4**.

## Tổng quan bài toán & Phương pháp
* **Mục tiêu:** Dự đoán xác suất lớp dương (`is_fraud`) trên tập dữ liệu giao dịch quy mô lớn (~700k dòng huấn luyện, ~300k dòng kiểm thử).
* **Độ đo đánh giá:** `LogLoss` và `ROC-AUC`.
* **Mô hình & Kỹ thuật chính:**
  * Mô hình baseline **Logistic Regression** (~`0.94168`).
  * Mô hình **CatBoostClassifier** (~`0.94164` ở cấu hình ban đầu), chuyển từ wrapper tùy chỉnh sang gọi trực tiếp `catboost.CatBoostClassifier` và `Pool` để ổn định huấn luyện và kiểm soát overfitting qua *early stopping*.
  * Kiểm định chéo phân tầng **5-fold `StratifiedKFold`** để tính dự đoán Out-Of-Fold (OOF) và trung bình xác suất trên tập test.
  * Hướng kết hợp (**blending**) xác suất giữa CatBoost và Logistic Regression.

## Cấu trúc thư mục dự kiến
> Cập nhật lại các đường dẫn dưới đây cho khớp 100% với cây thư mục thực tế trên nhánh của nhóm.

```text
INT3405E-4/
├── DataSolve/
│   └── output/              # train.csv, validation.csv, test_processed.csv, feature_list.txt
├── notebooks/               # Các notebook khám phá dữ liệu, huấn luyện, CV, blend
├── src/                     # Script huấn luyện / tiền xử lý / tạo submission (nếu có)
├── report/                  # File LaTeX / Word báo cáo theo mẫu FJCAI2027
├── requirements.txt
└── README.md
