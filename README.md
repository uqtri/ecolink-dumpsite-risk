# EcoLink: dự báo điểm nóng rác thải

Mã nguồn và dữ liệu để tái lập Bảng 5.2, Bảng 5.3 và Bảng 5.4 trong khóa luận EcoLink.

## Cài đặt

Cần Python 3.12. Trên macOS, LightGBM và XGBoost cần thêm `brew install libomp`.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Chạy

Chạy các lệnh từ thư mục gốc của kho.

```bash
PYTHONPATH=scripts .venv/bin/python scripts/compare_all_models.py
PYTHONPATH=scripts .venv/bin/python scripts/eval_grid_ablation.py
```

| Lệnh | Kết quả | Tệp ghi ra |
|---|---|---|
| `compare_all_models.py` | Bảng 5.2 (các dòng `nền ngẫu nhiên`) | `data_vn/national/compare_all_models.csv` |
| `eval_grid_ablation.py` | Bảng 5.3 và Bảng 5.4 | `outputs_2k_random/bang_5_3.csv`, `bang_5_4.csv`, `diem_luoi_ngoai_mau.csv` |

## Kết quả mong đợi

Bảng 5.2, trung bình ± độ lệch chuẩn qua 10 cách chia theo khối 10 km (70/15/15):

| Mô hình | AUC | PR-AUC |
|---|---|---|
| LightGBM | 0,730 ± 0,033 | 0,770 ± 0,029 |
| XGBoost | 0,725 ± 0,037 | 0,765 ± 0,031 |
| Random Forest | 0,722 ± 0,031 | 0,763 ± 0,029 |
| AdaBoost | 0,720 ± 0,029 | 0,727 ± 0,024 |
| SVM | 0,719 ± 0,037 | 0,739 ± 0,038 |
| Decision Tree | 0,707 ± 0,038 | 0,712 ± 0,035 |
| Logistic Regression | 0,695 ± 0,042 | 0,694 ± 0,048 |

Bảng 5.3, trên lưới 9.333 ô của TP. Hồ Chí Minh (222 ô có điểm rác): LightGBM đạt AUC 0,659 và bao phủ 17,6% số ô có điểm rác khi kiểm tra 10% diện tích.

Bảng 5.4: bỏ khoảng cách đến đường giao thông chính thì AUC giảm từ 0,730 xuống 0,579; chỉ dùng đặc trưng này thì AUC đạt 0,721.

## Dữ liệu

- `data_vn/national/r100.csv`: 1.028 điểm rác (`label = 1`) và 1.025 điểm nền ngẫu nhiên (`label = 0`), kèm bảy đặc trưng.
- `data_vn/national/r100_matched.csv`: cùng các điểm rác, nhưng điểm nền có khoảng cách đến đường tương đương điểm rác. Đây là thí nghiệm phụ, không dùng cho Bảng 5.2 đến 5.4.
- `outputs_2k_random/risk_grid.csv`: lưới dự báo TP. Hồ Chí Minh (phiên bản `hcm-2k-2026-12-29`).

Bảy đặc trưng: `dist_main_road`, `dist_canal`, `dist_marketplace`, `dist_entertainment` (khoảng cách, mét); `n_market` (số chợ, siêu thị trong 300 m); `n_restaurant` (số cơ sở ăn uống trong 1 km); `pop_density` (người/km²).

Tọa độ điểm rác được suy ra từ địa chỉ nên có thể lệch so với vị trí thực tế. Đặc trưng được tính từ [OpenStreetMap](https://www.openstreetmap.org/copyright) (© OpenStreetMap contributors, giấy phép ODbL) và [WorldPop](https://www.worldpop.org).

Kho này không gồm bước thu thập bài báo, định vị địa chỉ và tính đặc trưng.
