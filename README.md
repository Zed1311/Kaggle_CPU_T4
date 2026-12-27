# Kết quả huấn luyện đa seed trên Kaggle: NVIDIA Tesla T4 (CNN baseline và SNN)

Thư mục này lưu kết quả huấn luyện **Compact 1D-CNN** (baseline) và **SNN-ECG** (256 → 256 → 5, không bias, T = 32, K_SHIFT = 3, Soft Reset, QAT INT8 / INT16) với 4 seed trên Kaggle. Đợt này **không** chạy lại các phần Ablation A–F (03b).

## 1. Thông tin môi trường & lệnh chạy

- **Ngày chạy:** 24/12/2026
- **Thiết bị:** NVIDIA Tesla T4 (cuda, Kaggle, phiên T4 x2, code dùng một GPU)
- **Phiên bản:** PyTorch 2.11.0+cu130 · Python 3.13
- **Mã nguồn:** `SNN-ECG-KV260-PhaseAI`, commit `5f8e4a3`
- **Bộ seed:** 0, 1, 2, 42
- **Thời gian train SNN:** khoảng 1.231 giây cho 4 seed (25 epoch/seed)
- **Notebook:** `train_ecg_kaggle_colab.ipynb`

Lệnh tương đương với mỗi seed `<s>`:

```bash
python -u 04_Source_Code_Python/02_train_snn.py --seed <s> --ckpt snn_s<s>.pth --report-dir snn_s<s>_report
python -u 04_Source_Code_Python/02b_train_baseline_cnn.py   # notebook tạo bản sao để đổi seed và tên file lưu
```

## 2. Tệp trong thư mục

| Tệp | Nội dung |
|---|---|
| `cnn_s*.pth` | Trọng số và chỉ số test của CNN |
| `snn_s*.pth` | Trọng số SNN tại epoch tốt nhất theo Validation |
| `snn_s*.done` | Đánh dấu seed SNN đã train xong |
| `report4seed_trainning/snn_s*_report/` | Lịch sử train SNN (`.json`, `.csv`, `.png`) |
| `results_kaggle.csv` | Kết quả trên Test_DS2 do notebook ghi |
| `test_results_4_seed.json` | Kết quả chi tiết, tổng hợp và tính lại từ checkpoint sau khi train |

## 3. Tóm tắt kết quả chính

SNN dùng DPES θ = 2. Giá trị là trung bình ± độ lệch chuẩn mẫu của 4 seed, đơn vị %.

| Tập | SNN Acc | SNN Macro-F1 | CNN Acc | CNN Macro-F1 |
|---|---|---|---|---|
| Validation (14.396 nhịp) | 90,79 ± 0,41 | 58,56 ± 1,25 | 88,43 ± 1,63 | 55,64 ± 1,20 |
| Test_DS2 (49.691) | 89,74 ± 2,06 | 49,99 ± 1,91 | 89,67 ± 1,45 | 40,66 ± 0,99 |
| Test_DS2_Strict_21 (47.556) | 89,99 ± 2,08 | 50,12 ± 1,98 | – | – |
| Test_Full (51.827) | 90,01 ± 1,92 | 65,28 ± 1,91 | 89,92 ± 1,30 | 58,07 ± 0,59 |

- **SNN trên Test_Full:** DPES tiết kiệm trung bình 57,35% time step, 30.114 ACs/nhịp, 0 tràn số INT16.
- **CNN:** 7.141 tham số, 360.736 MACs/nhịp. INT8 chỉ áp dụng cho trọng số.
- **SNN:** 66.816 trọng số.

**Lưu ý khi đọc:** hai mô hình khác nhau về số tham số, đầu vào, hàm loss và số epoch (CNN 15, SNN 25). ACs và MACs là số phép tính, chưa phải số đo năng lượng. Val của CNN lấy từ log huấn luyện.

## 4. Đối chiếu nhanh với các nền tảng khác

- **So với Colab Tesla T4 (seed 42):** Best Epoch = 9, VTH1/2 = 134/287 và Acc / Macro-F1 trên Validation, Test_DS2, Test_Full trùng với số trong báo cáo Colab (PyTorch 2.14.1+cu130).
- **So với SPEC v3.0 (RTX 4060, 5 seed 42, 100, 2026, 7, 99):** Test_Full Macro-F1 65,28 ± 1,91 so với 65,03 ± 2,20; Accuracy 90,01 ± 1,92 so với 91,60 ± 0,79. Hai bộ seed khác nhau.

## 5. Biểu đồ lịch sử train (SNN)

### Seed 0
![Seed 0](report4seed_trainning/snn_s0_report/training_history.png)

### Seed 1
![Seed 1](report4seed_trainning/snn_s1_report/training_history.png)

### Seed 2
![Seed 2](report4seed_trainning/snn_s2_report/training_history.png)

### Seed 42
![Seed 42](report4seed_trainning/snn_s42_report/training_history.png)
