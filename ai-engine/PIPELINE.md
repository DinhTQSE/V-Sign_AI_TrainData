# V-Sign AI Pipeline

Tai lieu nay mo ta thu tu chay pipeline sau khi them video moi vao `raw_videos/`.

## 1. Them raw video

Dat video goc vao:

```text
raw_videos/
```

Dat ten file theo label:

```text
ca_phe_07.mp4
da_07.mp4
den_07.mp4
nong_07.mp4
sua_07.mp4
tra_07.mp4
```

Neu them label moi, dat ten tuong tu:

```text
ten_label_01.mp4
```

## 2. Cat video thanh tung gesture

Vi moi raw video co the chua nhieu lan lap dong tac, khong extract truc tiep tu `raw_videos/` de train.

Chay:

```powershell
python manual_video_cutter.py
```

Output:

```text
segmented_videos/<label>/<source_stem>_seq001.mp4
segmented_videos/manifest.csv
```

Phim chinh:

```text
SPACE  play/pause
1/2/3/4 toc do phat: 1x/2x/4x/8x
F      bat/tat flip ngang khi video bi guong
B      mark start
E      mark end
S      save segment
R      reset marks
A/D    step backward/forward 1 frame when paused
J/L    jump backward/forward 10 frames when paused
U/O    jump backward/forward 1 giay
N/P    next/previous video
Q/ESC  quit
```

Moi clip trong `segmented_videos/` nen la dung 1 gesture hoan chinh.

Neu video goc bi nguoc do hieu ung guong, bam `F` truoc khi save segment. Khi `FLIP=ON`, clip duoc luu ra `segmented_videos/` se bi flip ngang lai de chuan hoa orientation. Khong nen tron clip bi guong va clip dung chieu trong cung label.

Mac dinh cutter se luu clip ve toi da `1280px` chieu rong va toi da `30fps` de tranh bi treo khi cat cac file `.MOV` 4K/60fps. Thay doi neu can:

```powershell
python manual_video_cutter.py --max-output-width 1280 --max-output-fps 30
```

## 3. Extract landmarks ra CSV

Chay:

```powershell
python extract_features.py --input segmented_videos --output data_extracted
```

Output:

```text
data_extracted/<label>.csv
data_extracted/features_manifest.csv
```

Pipeline extract dang dung:

```text
MediaPipe Holistic
  -> interpolation bang landmark frame truoc neu mat detect
  -> EMA smoothing alpha=0.7
  -> normalize bang Nose lam goc
  -> video_id + 258 features + label
```

Can tranh:

```powershell
python extract_features.py --input raw_videos
```

Lenh tren chi dung neu moi raw video da la dung 1 gesture duy nhat.

## 4. Tao train/val/test split

Chay:

```powershell
python create_split_manifest.py --manifest data_extracted/features_manifest.csv --output data_extracted/split_manifest.csv
```

Script se tao:

```text
data_extracted/split_manifest.csv
```

Mac dinh script group cac clip theo source stem bang cach bo hau to `_seqNNN`, de cac clip cat tu cung mot raw video khong bi roi vao nhieu split khac nhau.

Neu sau nay manifest co cot `subject` hoac `session`, co the group theo cot do:

```powershell
python create_split_manifest.py --group-column subject
```

## 5. Augment landmarks

Chay:

```powershell
python augment_landmarks.py --input data_extracted --output data_augmented --split-manifest data_extracted/split_manifest.csv
```

Output:

```text
data_augmented/<label>.csv
data_augmented/split_manifest.csv
```

Augmentation dang dung:

```text
noise nhe
scale nhe
temporal crop
speed change
drop random frame
mask tam thoi left/right hand
```

## 6. Train model

Train tren data augmented:

```powershell
python train_lstm.py --data-dir data_augmented --split-manifest data_augmented/split_manifest.csv --model-dir models
```

Tuy chon hay dung:

```powershell
python train_lstm.py --data-dir data_augmented --split-manifest data_augmented/split_manifest.csv --model-dir models --epochs 150 --batch-size 32 --target-frames 60
```

Output:

```text
models/sign_language_cnn_lstm.pth
models/classes.npy
models/model_config.json
```

### Train demo bang toan bo data

Neu muc tieu la demo va chap nhan tradeoff khong co validation/test nghiem tuc, co the train bang toan bo data:

```powershell
python train_lstm.py --data-dir data_augmented_<runId> --model-dir models --epochs 80 --batch-size 32 --target-frames 60 --train-all --exclude-labels ""
```

Che do nay save model theo train loss tot nhat. Accuracy trong qua trinh train khong phai do chinh xac thuc te ngoai camera.

Model v2 dang dung:

```text
resample sequence ve 60 frames
  -> append velocity delta_t
  -> pose/left/right Conv1D branches
  -> BiLSTM
  -> temporal attention
  -> classifier
```

## 7. Evaluate model

Chay tren test split:

```powershell
python evaluate_model.py --data-dir data_augmented --model-dir models --split-manifest data_augmented/split_manifest.csv --split test
```

Output:

```text
reports/evaluation_*.csv
reports/confusion_matrix_*.csv
```

Metrics hien thi:

```text
accuracy
top-3 accuracy
per-class precision/recall/F1
confusion matrix
avg model latency
```

## 8. Chay inference

Webcam realtime:

```powershell
python inference.py
```

API server:

```powershell
python -m uvicorn api_server:app --host 0.0.0.0 --port 8000
```

## Checklist truoc khi train

- `segmented_videos/<label>/` co clip da cat.
- Moi clip = 1 gesture, khong chua nhieu lan lap.
- `data_extracted/` la output moi, khong tron voi CSV cu.
- `data_augmented/` duoc tao tu `data_extracted/`.
- `split_manifest.csv` duoc tao va propagate sang augmented data.
- Neu them label moi, sau train kiem tra `models/classes.npy` hoac API `/classes`.

## Them class idle/none

De giam false positive, nen them label `idle` hoac `none`.

Quy trinh:

1. Quay video nguoi dung khong lam gesture, tay ngoai frame, tay chuyen dong vo nghia.
2. Dat ten file:

```text
raw_videos/idle_01.mp4
raw_videos/idle_02.mp4
```

3. Cat cac doan thanh clip trong `segmented_videos/idle/`.
4. Chay lai tu buoc extract tro di.
