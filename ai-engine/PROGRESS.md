# V-Sign AI Engine — Progress Tracker

> **Mục tiêu:** Xây dựng hệ thống nhận diện ngôn ngữ ký hiệu tiếng Việt theo thời gian thực bằng LSTM + MediaPipe.

---

## ✅ Đã hoàn thành

### 🏗️ Hạ tầng & Môi trường
- [x] Tạo virtual environment (`venv`) với Python
- [x] Cài đặt đầy đủ dependencies: `torch`, `mediapipe`, `opencv-python`, `numpy`, `pandas`, `scikit-learn`, `tqdm`
- [x] Ghim `mediapipe==0.10.9` để dùng `mp.solutions.holistic` (tương thích training data)

### 📦 Thu thập & Xử lý dữ liệu
- [x] Script `extract_from_video.py` — trích xuất landmarks từ video có sẵn
  - Interactive recording mode (toggle `r`/`s` để bắt đầu/dừng từng sequence)
  - Batch mode — xử lý toàn bộ thư mục `raw_videos/`
  - Mỗi sequence gắn `video_id` riêng để group thành chuỗi cho LSTM
- [x] Module `feature_engineering.py`
  - `normalize_landmarks()` — chuẩn hóa tọa độ dùng Nose làm điểm gốc
  - `compute_features()` — tính 15 engineered features bổ sung (distances, angles, hand openness)
- [x] Pipeline xử lý: Interpolation → EMA Smoothing (α=0.7) → Normalize
- [x] Thu thập data cho **6 từ**: `ca_phe`, `da`, `den`, `nong`, `sua`, `tra`
- [x] Format CSV: `video_id + 258 landmarks + label` (260 cột)
- [x] 776 sequences, seq length min=2 / max=1203 / mean=190.3

### 🧠 Training — v1: LSTM thuần (đã backup)
- [x] Kiến trúc: 2-layer LSTM (hidden=128) + FC
- [x] `pack_padded_sequence` xử lý sequence độ dài khác nhau
- [x] Kết quả: ~98% Val Accuracy — **overfitting**, nhận diện thực tế kém
- [x] Backup model: `models/sign_language_lstm_BACKUP_lstm_only.pth`

### 🧠 Training — v2: Conv1D + LSTM (hiện tại)
- [x] **Nâng cấp kiến trúc** theo hướng tiếp cận lai được đề xuất trong nghiên cứu:
  ```
  Input (B, T, 258)
    → Conv1D(kernel=3) + BatchNorm + ReLU  ← học vận tốc/hướng 3 frame liên tiếp
    → MaxPool(2)                            ← giảm seq_len xuống 1/2
    → LSTM-1 (128 hidden, return sequences)
    → Dropout(0.4)                          ← tăng từ 0.2 → 0.4
    → LSTM-2 (64 hidden, last state)
    → FC(32) → FC(num_classes)
  ```
- [x] Thêm `weight_decay=1e-4` (L2 regularization)
- [x] Thêm `ReduceLROnPlateau` — tự giảm LR khi val_loss đình trệ
- [x] Gradient clipping (`max_norm=1.0`)
- [x] Stratified train/val split
- [x] Model mới lưu vào: `models/sign_language_cnn_lstm.pth`

### 🎥 Inference thời gian thực
- [x] Dùng `mp.solutions.holistic` (khớp hoàn toàn với training pipeline)
- [x] **State Machine**: `IDLE → COLLECTING → COOLDOWN`
- [x] Feature pipeline khớp 100%: Interpolation + EMA + Normalize
- [x] Camera auto-detection (index 0–4, hỗ trợ `CAP_DSHOW`)
- [x] Request HD resolution (1280×720)
- [x] `inference.py` đã cập nhật dùng class `SignLanguageCNNLSTM` mới

### 🐛 Bug đã sửa
- [x] **MediaPipe API mismatch**: Chuyển từ Tasks API (mới) → `mp.solutions.holistic` (khớp training)
- [x] **Left/Right hand hoán đổi**: Xử lý MediaPipe trên frame gốc, chỉ flip frame để hiển thị
- [x] **Landmark vẽ sai vị trí**: Vẽ landmark trên frame gốc rồi flip cả frame
- [x] **Sliding window gây noise**: Thay bằng State Machine, predict 1 lần sau mỗi cử chỉ hoàn tất
- [x] **Độ phân giải thấp**: Request 1280×720, resize nếu frame < 640×480
- [x] **`ReduceLROnPlateau` verbose error**: Xóa `verbose=True` không tương thích PyTorch mới


---

## 🔧 Đang tiến hành / Cần kiểm tra

- [ ] Xác nhận độ chính xác của inference thực tế với từng từ trong 6 từ
- [ ] Kiểm tra inference hoạt động ổn định trong điều kiện ánh sáng khác nhau

---

## 📋 Cần làm tiếp theo

### 🎯 Cải thiện chất lượng nhận diện
- [ ] **Thu thập thêm data** — mỗi từ cần ít nhất 50–100 sequences đa dạng (góc quay, người khác nhau, ánh sáng khác nhau)
- [ ] **Thêm class "Idle/None"** — train model nhận ra trạng thái không có cử chỉ để tránh false positive
- [ ] **Data augmentation** — xoay nhẹ, scale, thêm noise vào landmarks để tăng tính robust
- [ ] **Retrain model** sau khi có thêm data

### 🔌 Tích hợp Backend
- [ ] Đóng gói inference thành REST API (Flask hoặc FastAPI)
- [ ] Endpoint nhận frame/video stream → trả về predicted label + confidence
- [ ] Deploy lên server hoặc chạy local cho backend gọi vào
- [ ] Copy `feature_engineering.py` sang `backend/utils/feature_engineering.py` (đồng bộ theo comment trong file)

### 📱 Tích hợp Frontend / App
- [ ] Kết nối webcam stream từ browser/app → gửi lên API
- [ ] Hiển thị kết quả nhận diện lên UI
- [ ] Xử lý latency và UX khi đang collecting

### 🚀 Mở rộng từ vựng
- [ ] Xác định danh sách từ cần hỗ trợ (hiện tại: 6 từ đồ uống)
- [ ] Quay và extract data cho các từ mới
- [ ] Retrain model với vocabulary mở rộng

### 🧪 Kiểm thử & Đánh giá
- [ ] Viết script đánh giá confusion matrix trên test set
- [ ] Đo thời gian inference (latency) trên hardware thực tế
- [ ] Test với người dùng khác (ngoài người quay data)

---

## 📁 Cấu trúc Project

```
ai-engine/
├── data/                      # Training CSVs (ca_phe.csv, da.csv, ...)
├── models/                    # Trained model artifacts
│   ├── sign_language_lstm.pth
│   └── classes.npy
├── raw_videos/                # Input videos for extraction
├── mediapipe_models/          # MediaPipe task model files
├── feature_engineering.py     # ⚠️ PHẢI đồng bộ với backend
├── extract_features.py        # Extract từ webcam realtime
├── extract_from_video.py      # Extract từ video có sẵn (interactive)
├── train_lstm.py              # Training script
├── inference.py               # Realtime inference
├── requirements.txt
└── PROGRESS.md                # File này
```

---

## 🔑 Ghi chú kỹ thuật quan trọng

| Vấn đề | Giải pháp |
|--------|-----------|
| MediaPipe version | Dùng `mediapipe==0.10.9` với `mp.solutions.holistic` |
| Python version | Cần Python 3.11 (3.14 không tương thích) |
| Feature pipeline | Phải giống hệt: Interpolation → EMA (α=0.7) → Normalize (nose anchor) |
| Input size | 258 = 33×4 (pose) + 21×3 (left hand) + 21×3 (right hand) |
| Camera flip | MediaPipe đọc frame gốc, flip sau để display — tránh hoán đổi left/right |
| `feature_engineering.py` | Phải copy sang backend khi deploy — KHÔNG được khác nhau |

---

*Cập nhật lần cuối: 2026-05-13*
