# skeleton-depth-track

Pipeline realtime: **video → depth (Depth Anything V2) → pose + tracking (YOLO-pose + ByteTrack) → pseudo-3D skeleton (x, y, depth) theo từng track_id**, xuất video xem trực quan **và** file dữ liệu có cấu trúc để đưa vào model action recognition ở bước sau.

Đây là bản chuyển từ notebook Kaggle (chạy trên T4) sang chạy local, thiết kế để test trên GPU yếu hơn (ví dụ **RTX 2050 4GB VRAM**).

## Cấu trúc

```
skeleton-depth-track/
├── configs/default.yaml       # toàn bộ tham số tốc độ/độ chính xác nằm ở đây
├── src/
│   ├── depth_model.py         # wrapper ONNX Runtime FP16 cho Depth Anything V2
│   ├── pose_model.py          # wrapper YOLO-pose (Ultralytics) + tracking + sample depth theo khớp
│   ├── data_writer.py         # ghi skeleton+depth ra .jsonl (streaming, không tốn RAM)
│   └── pipeline.py            # kiến trúc 3 luồng: reader / infer / writer
├── scripts/
│   ├── prepare_models.py      # tải + export/convert model 1 lần duy nhất
│   └── run.py                 # entrypoint chạy pipeline
├── models/                    # model đã convert sẽ nằm ở đây (gitignore)
├── outputs/                   # video + file skeleton data xuất ra (gitignore)
└── requirements.txt
```

## Cài đặt (local, Windows/Linux đều được)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Cần bản `torch` có hỗ trợ CUDA khớp với driver GPU (RTX 2050) — cài theo hướng dẫn tại https://pytorch.org/get-started/locally/ nếu `pip install -r requirements.txt` không tự lấy đúng bản CUDA. Kiểm tra nhanh:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Nếu in ra tên GPU (RTX 2050) là ổn.

## Chuẩn bị model (chạy 1 lần)

```bash
python scripts/prepare_models.py --pose-weights /duong/dan/toi/pose_model.pt
```

`--pose-weights` trỏ tới file `.pt` YOLO-pose bạn đã có sẵn (bộ 26 keypoint dùng trong notebook Kaggle) — copy file đó về máy local trước. Script sẽ:
1. Clone repo `Depth-Anything-V2` (chứa code định nghĩa kiến trúc model).
2. Tải checkpoint PyTorch Depth Anything V2 (bản `vits`, nhẹ nhất) — **giữ nguyên định dạng PyTorch (.pth)**, đúng như cách notebook Kaggle đang chạy (không qua ONNX).
3. Copy pose weights vào `models/`.

## Chạy realtime

```bash
python scripts/run.py --source 0                     # webcam
python scripts/run.py --source path/to/video.mp4      # file video
```

Kết quả:
- `outputs/annotated.mp4` — video depth + skeleton để xem.
- `outputs/skeleton_data.jsonl` — mỗi dòng 1 frame, chứa `frame_idx`, và với mỗi `track_id`: toạ độ khớp `(x, y)`, độ tin cậy, và **depth tại từng khớp** — dùng trực tiếp cho model action recognition (ST-GCN hoặc tương tự) mà không cần đọc lại video.

Cuối phiên chạy in ra báo cáo FPS + latency từng giai đoạn (depth / pose / tổng).

## RTX 2050 (4GB VRAM) — lưu ý quan trọng

2050 mobile yếu hơn T4 khá nhiều và **VRAM chỉ 4GB** (so với T4 16GB) — notebook Kaggle chạy batch=30 @ input_size 392 sẽ **không** chạy nổi trên 2050. Bản local này đã đổi mặc định về `batch_size: 1`, `input_size: 252` cho phù hợp. Nếu vẫn chậm/OOM, chỉnh tiếp theo thứ tự:

1. `pose.imgsz`: hạ xuống `256` hoặc `224` (mặc định 320) — giảm tải nhiều nhất, ảnh hưởng độ chính xác ít.
2. `depth.input_size`: hạ tiếp xuống `224` (vẫn phải chia hết cho 14).
3. `pose.every_n_frames`: đặt `2` → chỉ chạy pose mỗi 2 frame, giữ depth mỗi frame (đỡ ~50% tải pose).
4. `depth.use_torch_compile`: giữ `false`. Trên GPU consumer, `torch.compile` có thể warmup rất lâu hoặc lỗi tùy driver/kernel — không đáng để đánh đổi cho video ngắn, khác với trên Kaggle T4 nơi nó đáng dùng.
5. Nếu vẫn tràn VRAM: đóng các ứng dụng dùng GPU khác, hoặc giảm độ phân giải input qua `pipeline.resize_input_to`.
6. Không nhất thiết phải đạt đúng 30 FPS — vì mục tiêu cuối là feed dữ liệu skeleton cho action recognition (không phải cảnh báo tức thời), có thể chấp nhận 15-20 FPS ổn định thay vì ép 30 FPS làm rớt frame/OOM.
7. Bản Kaggle gốc có `time.sleep()` để ghìm tốc độ khớp thời lượng video gốc — bản local **đã bỏ hẳn** throttle này vì mục tiêu là chạy nhanh nhất có thể, không phải mô phỏng đúng nhịp thời gian thực của video nguồn.

## Ghi chú

- Track ID được giữ ổn định bằng ByteTrack (qua Ultralytics `.track(persist=True)`), quan trọng để chuỗi hành động của một người không bị đứt gãy giữa chừng.
- Depth ở đây là depth **ước lượng tương đối** (monocular), không phải depth thật — vẫn hữu ích làm chiều thứ 3 cho skeleton (pseudo-3D) trong action recognition, nhưng đừng dùng để đo khoảng cách tuyệt đối.
