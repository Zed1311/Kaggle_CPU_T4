# Kaggle_CPU_T4 — Phase AI (4-Seed Verification on Tesla T4)

Ghi chú hạ tầng: các lượt huấn luyện/đánh giá 4 seed (`0, 1, 2, 42`) chạy trên **GPU Kaggle Tesla T4** (commit `5f8e4a3e2338b93f657d4d70564f5afb5d26e18b`), phạm vi Phase AI (chưa gồm tổng hợp RTL/đo công suất trên Kria KV260).

## Tệp trong repo
- `test_results_4_seed.json`: kết quả đánh giá chi tiết 4 seed (SNN `int_dpes`, `fp32_shadow`, `fp32_qat` và CNN).
- `training_history_all_seeds.json` & `training_history_4_seed.png`: lịch sử huấn luyện và biểu đồ đối chiếu.
- `results_kaggle.csv`: bảng tổng hợp rút gọn từ Kaggle.
- Báo cáo PDF trao đổi mentor (bản đã rà soát/cập nhật).

## Tóm tắt nhanh (4 seed, Test_Full)
- **SNN INT8/16 + DPES (`θ = 2`)**: `90.01% ± 1.92%` Acc, `65.28% ± 1.91%` Macro-F1, trung bình `30,114` AC/nhịp, `0` tràn số INT16.
- **1D-CNN INT8 baseline**: `89.92% ± 1.30%` Acc, `58.07% ± 0.59%` Macro-F1 (`360,736` MACs/nhịp).
- **Chuẩn khóa RTL (`export_vivado/`, Epoch 3)**: vẫn giữ làm mốc đối chiếu 0-bit error (`04b_golden_model_fixed_point.py`), không thay thế bằng checkpoint train lại.
