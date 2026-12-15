# TAMT + ReTHA trên VideoMAE

Triển khai độc lập theo [phân tích tích hợp đã duyệt](../TAMT_ReTHA_INTEGRATION_ANALYSIS.md). Mã nguồn trong `../TAMT/` và `../ReTHA/` được đọc lại khi cần, không sửa hoặc ghi đè. Không dùng CLIP, text prompt hoặc checkpoint ngoài thiết lập nguồn của TAMT.

**Cập nhật theo xác nhận của người dùng:** config HMDB51 mặc định đọc frame JPG hiện có trong `../data/HMDB51`. Giữ nguyên class/video split TAMT và spatial augmentation; temporal sampling trên JPG là biến thể được phép, không tuyên bố tương đương raw-video protocol gốc.

## Kiến trúc đã triển khai

```mermaid
flowchart TD
    E[Episode từ split TAMT] --> S[Support: N × K videos]
    E --> Q[Query: N × Q videos]
    S --> V[VideoMAE-S frozen weights + LoRA Q/K/V]
    V --> B[ReTHA trước block 6–11: bank support theo layer]
    B --> P[Mean tokens + fc_norm nguồn → class prototypes]
    Q --> W[Encoder cùng tham số + bank support chỉ đọc]
    W --> F[Mean tokens + fc_norm nguồn]
    P --> M[Metric TAMT]
    F --> M
    M --> L[Query cross-entropy khi train target base]
```

- Video: `[B,3,16,112,112]`; Conv3D tubelet `(2,16,16)` → `[B,392,384]`, grid `8×7×7`, không có CLS.
- Encoder giữ phép tính attention/MLP/LayerNorm và positional embedding nguồn. Bỏ TAA, temporal convolution cuối và toàn bộ GTMT khỏi nhánh ReTHA.
- Trọng số pretrained, kể cả `fc_norm`, luôn `requires_grad=False`. Không bọc cả encoder bằng `no_grad()` khi training: gradient vẫn phải đi xuyên các phép biến đổi frozen để tới adapter trước đó.
- LoRA riêng Q/K/V trên 12 block: rank 16, scaling `8/16`, dropout 0.25, B khởi tạo bằng 0. Có **442.368** tham số LoRA và **12** alpha/beta: tổng **442.380** tham số học ở mode `full`.
- ReTHA dùng recurrence top-5, leave-one-video-out, motion, tube matching bán kính 1 + EMA 0.5, head/tail 10%, lambda 0.5. Hook trước block 6–11, đánh số từ 0. `pool=1` vì grid 7×7 không chia hết cho 2. Alpha layer 8 khởi tạo 0.2; alpha khác 0; beta 0.05.
- Bank, anchor, matching, hard top-k đều stop-gradient. Phép cộng/trừ token thực hiện ngoài `no_grad`, nên alpha/beta và đường residual/LoRA vẫn nhận gradient. Bank chỉ tồn tại trong một episode; không lưu vào checkpoint.
- 1-shot dùng một clip/video. Support không có tham chiếu cùng lớp độc lập: khóa head **sau** tube smoothing; anchor fallback là mean có trọng số motion, hoặc mean đều nếu video tĩnh. Loại lớp không có tham chiếu khỏi push target. Query vẫn có đủ support classes và thực hiện pull/push.
- Prototype = mean feature support theo lớp. Metric đúng TAMT: dot product cho 1-shot, negative squared Euclidean cho 5-shot; không thêm cosine normalization, temperature hay classifier mới.
- Train target base bằng query cross-entropy, validation chọn checkpoint trên target val. Novel testing chỉ forward: không reset adapter, không optimizer/inner-loop trên support novel, không dùng nhãn query để dựng bank.

## Các file chính

| File | Chức năng |
|---|---|
| `tamt_retha/models/videomae.py` | Encoder giữ tên/key pretrained, hook trước block, gradient checkpointing |
| `tamt_retha/models/lora_qkv.py` | LoRA được cộng vào QKV thực sự; không merge vào pretrained weights |
| `tamt_retha/models/retha_tokens.py` | Adapter token không CLS, bank/anchor, validity guard 1-shot |
| `tamt_retha/methods/episodic_retha.py` | Support/query forward, prototype, metric và CE |
| `tamt_retha/methods/tamt_baseline.py` | TAA + GTMT gốc để so sánh trên cùng episode loader |
| `tamt_retha/data/tamt_data.py` | Đọc split gốc, remap đường dẫn, preprocessing TAMT, manifest episode |
| `tamt_retha/data/frame_data.py` | Backend JPG được chọn tường minh; sort tự nhiên, lấy 16 frame, lặp frame cho clip ngắn |
| `tamt_retha/checkpoint_io.py` | Load nghiêm ngặt `module`, kiểm tra shape/key, SHA-256, atomic save |
| `tamt_retha/runner.py` | Train, validation, resume, novel evaluation và provenance |
| `train.py`, `evaluate.py` | CLI |
| `configs/*.json` | Protocol theo dataset |
| `smoke_test.py`, `tests/` | Kiểm thử kỹ thuật; không sinh kết quả benchmark |

## Môi trường và checkpoint nguồn

Đã kiểm thử với Python 3.11.15, PyTorch 2.11.0+cu128 trong môi trường `manta` hiện có. `requirements.txt` liệt kê dependencies; chưa thay đổi hoặc cài lại môi trường của bạn.

```bash
cd /home/iec/disk2/TrongTV/ICCV/TAMT_ReTHA
export PYTHON_BIN=/home/iec/disk2/TrongTV/miniconda3/envs/manta/bin/python
```

Checkpoint đã có tại `../TAMT/checkpoints/pretrained/112112vit-s-140epoch.pt`. Loader đọc `checkpoint['module']`, khớp 160 tensor encoder và bỏ classifier nguồn 364 lớp. Không dùng loader suy đoán loại checkpoint từ tên đường dẫn của TAMT. SHA-256 của checkpoint được ghi trong mọi run; giá trị đã kiểm tra:

```text
228b4906e363d141bae2ea9d8edd3845b8002b07da2963c6da817bc6682f2f65
```

## Dữ liệu và so sánh công bằng

### Diving48: MP4 từ Hugging Face đã cấu hình

`configs/diving48.json` ánh xạ `/hd2/Diving48/rgb` trong filelist TAMT tới `../data/Diving48/extracted/rgb/`, dùng `data_format=video`. Toàn bộ split TAMT có file tương ứng: base 13.478 video/36 lớp, val 1.632 video/6 lớp, novel 2.929 video/6 lớp. Membership và JSON nguồn giữ nguyên; video không cần sao chép. Checksum archive và inventory sau giải nén nằm tại `../data/Diving48/inventory.json`.

Training trong môi trường manta + CUDA/MPS:

```bash
bash scripts/train_diving48.sh 5
# Hoặc chạy run riêng cho 1-shot:
bash scripts/train_diving48.sh 1
```

Launcher kiểm tra dữ liệu rồi train **25 epochs, 300 train + 150 validation episodes/epoch**, 5-way, Q=12, LR=1e-3, FP32. Khởi tạo từ VideoMAE nguồn Kinetics, học LoRA/ReTHA; checkpoint ở `runs/diving48_video/full/5way_5shot/` hoặc `5way_1shot/`. Resume:

```bash
bash scripts/train_diving48.sh 5 \
  --resume runs/diving48_video/full/5way_5shot/last_model.pt
```

Novel evaluation sau khi có checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 CUDA_MPS_PIPE_DIRECTORY=/tmp/tamt_retha_no_mps \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
"$PYTHON_BIN" -B evaluate.py --config configs/diving48.json \
  --shot 5 --mode full --device cuda \
  --checkpoint runs/diving48_video/full/5way_5shot/best_model.pt \
  --out runs/diving48_video/full/5way_5shot/novel_best
```

Config Diving48 giữ test budget TAMT: **2.000 episodes × 3 repetitions = 6.000 episodes**. Để test nhanh một lần 2.000 episodes, thêm `--test-repeats 1`; ghi rõ budget khi báo cáo. Việc này không thay đổi số shot. Config và launcher không tự khởi chạy full training trong quá trình chuẩn bị.

Kiểm tra dữ liệu hoặc chạy lại smoke test (mỗi stage 1 episode cho từng shot):

```bash
"$PYTHON_BIN" -B train.py --config configs/diving48.json --shot 5 --validate-data
"$PYTHON_BIN" -B data_smoke_test.py --config configs/diving48.json \
  --out validation/my_diving48_video_smoke.json
```

### UCF101: video AVI local đã cấu hình

`configs/ucf101.json` dùng `data_format=video`, ánh xạ đường dẫn tác giả qua `data_indexes/ucf101`. Index gồm symlink tới **13.320 AVI** có sẵn trong `/home/iec/disk2/TrongTV/Manta/ucf101/{train,val,test}`; không sao chép hoặc chỉnh sửa video. Cả base 9.154/70 lớp, val 1.421/10 lớp, novel 2.745/21 lớp đều đủ file theo JSON TAMT. Tên thư mục train/val/test ở nguồn chỉ là nơi lưu trữ; không dùng chúng để quyết định membership TAMT.

Nếu cần tạo lại index sau khi di chuyển thư mục tích hợp:

```bash
"$PYTHON_BIN" -B scripts/prepare_ucf101.py
"$PYTHON_BIN" -B train.py --config configs/ucf101.json --shot 5 --validate-data
```

Script từ chối video thiếu, có nhiều ứng viên hoặc entry index xung đột. Đường dẫn và split hashes ghi tại `validation/ucf101_data_index.json`. Backend video gọi sampling và augmentation TAMT gốc; không dùng backend JPG HMDB51 cho UCF101.

Full training trong môi trường manta + CUDA/MPS:

```bash
bash scripts/train_ucf101.sh 5
# Hoặc train một run riêng cho 1-shot:
bash scripts/train_ucf101.sh 1
```

Mặc định 25 epochs, 300 train + 150 validation episodes/epoch, Q=12, Adam LR=1e-3, FP32; mỗi run khởi tạo từ checkpoint nguồn Kinetics. Output: `runs/ucf101_video/full/5way_5shot/` hoặc `5way_1shot/`. Script chỉ khởi chạy training khi người dùng chạy lệnh. Resume:

```bash
bash scripts/train_ucf101.sh 5 \
  --resume runs/ucf101_video/full/5way_5shot/last_model.pt
```

Novel testing best checkpoint, sau khi có checkpoint training:

```bash
CUDA_VISIBLE_DEVICES=0 CUDA_MPS_PIPE_DIRECTORY=/tmp/tamt_retha_no_mps \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
"$PYTHON_BIN" -B evaluate.py --config configs/ucf101.json \
  --shot 5 --mode full --device cuda \
  --checkpoint runs/ucf101_video/full/5way_5shot/best_model.pt \
  --out runs/ucf101_video/full/5way_5shot/novel_best
```

Best-checkpoint protocol UCF101: 2.000 episodes, 1 repetition. Với shot=1 đổi cả `--shot` và thư mục checkpoint/output. Để so sánh baseline trên cùng dữ liệu, dùng config này với `--mode tamt` và thư mục run riêng.

### HMDB51: backend JPG được người dùng cho phép

**HMDB51 đã cấu hình để dùng dữ liệu JPG local theo xác nhận của bạn.** `configs/hmdb51.json` có `data_format="frames"`, `frame_root="../../data/HMDB51"`. Mapping cố định từ `.../class/video.avi` trong JSON gốc sang `frame_root/class/video/`, không sửa JSON. Đã đối chiếu đủ 4.280 base + 1.194 val + 1.292 novel video ID, không thiếu thư mục và không loại bỏ clip ngắn.

Backend JPG sort tên ảnh theo thứ tự số, chia dãy ảnh thành 16 đoạn theo biên `floor(i*L/16)`, lấy ngẫu nhiên một ảnh trong mỗi đoạn. Nếu L<16, lặp ảnh ở các đoạn rỗng để vẫn có 16 frame trải trên toàn clip. Mọi split dùng cùng quy tắc stochastic này với seed được ghi trong manifest. 2.498 clip có ít hơn 16 JPG vẫn được giữ lại. Không nội suy ảnh và không ghép JPG thành video giả.

Frame đã được trích xuất/nén trước khi đến loader nên không khôi phục được frame rate hay nội dung frame gốc bị bỏ. Vì vậy so sánh công bằng cần chạy cả `--mode tamt` và các ablation bằng **cùng backend JPG**, seed và manifests. Không so trực tiếp như cùng preprocessing với số liệu raw-video được công bố.

Backend video vẫn có trong `configs/hmdb51_video.json`; nó yêu cầu video thật và không fallback sang JPG. Ví dụ trong file đó, thay `path_map: []` bằng mapping tới thư mục video gốc:

```json
"path_map": [
  {
    "from": "/home/wyll/DeepBDC/filelist/hmdb51/hmdb51_org",
    "to": "/duong/dan/thuc/den/hmdb51_org"
  }
]
```

`to` là ví dụ cần thay **chỉ khi chọn backend video**. Config JPG mặc định không cần `path_map`. Đường dẫn tương đối được giải theo thư mục chứa config. Không thay nội dung `base.json`, `val.json`, `novel.json` của TAMT. Kiểm tra dữ liệu JPG trước khi train:

```bash
"$PYTHON_BIN" -B train.py --config configs/hmdb51.json --shot 5 --validate-data
```

Spatial preprocessing gọi trực tiếp `TAMT/data/dataset.py::VideoClsDataset._aug_frame` thông qua `getitem()`: **train, val và test đều dùng mode train**, gồm RandAugment, crop/flip, ImageNet normalization và random erasing. Giữ cả thiết lập `data_set='k400'` mặc định của loader nguồn. Backend video giữ temporal sampling nguồn; backend JPG dùng quy tắc 16 đoạn vừa mô tả. Không đổi test thành center crop. Video/frame lỗi decode được báo ngay thay vì retry vô hạn hoặc bỏ mẫu.

Sampler vẫn chọn N lớp và K+Q video/lớp không hoàn lại, support đứng trước query. RNG được tách khỏi RNG mô hình và seed augmentation riêng từng video; episode manifest được lưu cho từng epoch/repetition. Vì vậy các mode dùng cùng seed/config sẽ có cùng video và augmentation, độc lập số worker. **Không khẳng định chuỗi draw trùng từng phần tử với sampler TAMT cũ khi chỉ đặt cùng seed**; để paired comparison, chạy baseline TAMT bằng runner này cùng cấu hình.

| Config | Base/val/novel classes | Epoch | Train/val episodes mỗi epoch | Q/lớp | LR | Novel episodes × repetitions, best |
|---|---:|---:|---:|---:|---:|---:|
| `hmdb51` | 31/10/10 | 30 | 600/300 | 12 | 1e-3 | 2000 × 5 |
| `ucf101` | 70/10/21 | 25 | 300/150 | 12 | 1e-3 | 2000 × 1 |
| `ssv2full` | 64/12/24 | 30 | 600/300 | 12 | 5e-4 | 1000 × 5 |
| `diving48` | 36/6/6 | 25 | 300/150 | 12 | 1e-3 | 2000 × 3 |
| `rareact` | 48/8/8 | 40 | 600/500 | 1 | 1e-6 | 500 × 5 |

Adam, weight decay 5e-4, cosine `T_max=80`, `eta_min=1e-7`, không thêm gradient clipping hay loss phụ. Các budget trên lấy từ shell scripts TAMT cho **best checkpoint**. Nếu báo cáo last checkpoint theo scripts gốc, UCF101 dùng 5 repetitions, SSv2Full dùng 3: truyền `--test-repeats` tương ứng. Các dataset khác giữ như bảng.

## Chạy 5-way 1-shot và 5-shot

Sau khi `--validate-data` thành công:

```bash
bash scripts/train_hmdb51.sh 1
bash scripts/train_hmdb51.sh 5
```

Launcher HMDB51 dùng Python trong môi trường `manta`, CUDA device 0 và `CUDA_MPS_PIPE_DIRECTORY=/tmp/tamt_retha_no_mps` theo mặc định; có thể override bằng environment. Script kiểm tra dữ liệu rồi train shot đã chọn, output tách riêng trong `runs/hmdb51_frames/`. Không tự chạy novel evaluation sau training. Script tổng quát `run_dataset.sh` vẫn hỗ trợ train + evaluate theo dataset; UCF101 và Diving48 đã có launcher riêng như trên, các config video SSv2Full/Rareact chưa có đường dẫn dữ liệu local hợp lệ.

Lệnh riêng cho 1-shot:

```bash
"$PYTHON_BIN" -B train.py --config configs/hmdb51.json --shot 1 \
  --out runs/hmdb51_frames/full/5way_1shot

"$PYTHON_BIN" -B evaluate.py --config configs/hmdb51.json --shot 1 \
  --checkpoint runs/hmdb51_frames/full/5way_1shot/best_model.pt \
  --out runs/hmdb51_frames/full/5way_1shot/novel_best
```

Resume dùng config ban đầu và checkpoint **trong chính thư mục run**:

```bash
"$PYTHON_BIN" -B train.py --config configs/hmdb51.json --shot 1 \
  --out runs/hmdb51_frames/full/5way_1shot \
  --resume runs/hmdb51_frames/full/5way_1shot/last_model.pt
```

Resume tại ranh giới epoch; checkpoint lưu model, optimizer, scheduler, scaler, RNG, history, source hash và split/code provenance. Episode chưa hoàn tất của epoch bị gián đoạn sẽ chạy lại. Config/runtime/code/split thay đổi bị từ chối khi resume; không ghi đè một run có sẵn bằng training mới. Evaluation kiểm tra model config, split hashes và source-code hashes.

Các mode ablation:

| Mode | Tham số học | Cách dùng |
|---|---|---|
| `full` | LoRA + ReTHA alpha/beta | Mặc định |
| `lora_only` | LoRA | `--mode lora_only` ở train và evaluate |
| `retha_only` | ReTHA alpha/beta | `--mode retha_only` ở cả hai lệnh |
| `tamt` | Trainability TAA/GTMT gốc, gồm `fc_norm` như TAMT | `--mode tamt`; FP32 |
| `frozen` | Không học | Chỉ evaluate, `--mode frozen`, không truyền adapted checkpoint |

Các run so sánh cần cùng dataset, shot, query, seed và preprocessing. Baseline `tamt` giữ forward episode chung như nguồn, bao gồm BatchNorm của GTMT; nhánh ReTHA không thêm BatchNorm. Chế độ `tamt` chỉ dùng để đo baseline, không thuộc kiến trúc backbone-frozen của phương án tích hợp.

Mặc định FP32. `--amp bf16`/`fp16` là lựa chọn bổ sung cần dùng nhất quán khi so sánh; kết quả kiểm chứng chính hiện tại là FP32. Gradient checkpointing bật trong configs, chỉ recompute transformer block; bank mutation nằm ngoài checkpoint. `query_chunk=4` chia query forward, nhưng graph các chunk vẫn tồn tại đến backward chung của episode; đây không phải cơ chế giới hạn toàn bộ activation memory theo một chunk.

Mỗi run lưu `config.json`, `provenance.json`, `history.json`, các checkpoint, manifest episode và log loss/accuracy từng episode. Evaluation lưu `summary.json` gồm mean accuracy, CI95 từng repetition (`1.96 * std(ddof=0) / sqrt(episodes)` như TAMT), số episode, source/checkpoint hash. Không dùng accuracy trên novel để chọn checkpoint.

## Kiểm thử

Xem [VALIDATION.md](VALIDATION.md) và các JSON trong `validation/` để biết kết quả và giới hạn cụ thể.

```bash
CUDA_VISIBLE_DEVICES='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  "$PYTHON_BIN" -B -m pytest -q tests

"$PYTHON_BIN" -B smoke_test.py --device cuda --query 12
```

Trong môi trường máy hiện tại, CUDA/autograd ban đầu bị kẹt khi kết nối MPS mặc định. Các lần kiểm chứng thành công dùng biến riêng cho tiến trình:

```bash
export CUDA_MPS_PIPE_DIRECTORY=/tmp/tamt_retha_no_mps
export CUDA_VISIBLE_DEVICES=0
```

Không thay đổi hoặc dừng dịch vụ MPS của máy. Đây là workaround đã dùng trên môi trường hiện tại, không phải yêu cầu thuật toán.

`smoke_test.py` dùng tensor ngẫu nhiên, full VideoMAE-S, checkpoint nguồn thật và một bước optimizer cho mỗi shot; kiểm tra loss/gradient hữu hạn, frozen weights không đổi và novel-style forward. Unit tests dùng thêm encoder nhỏ và video tổng hợp để kiểm tra resume/decoder nhanh. **Chưa có kết quả full benchmark hoặc bằng chứng cải thiện so với TAMT.**

Smoke test dữ liệu JPG thật (1 train + 1 val + 1 novel episode cho mỗi shot, giữ Q=12, model đầy đủ):

```bash
"$PYTHON_BIN" -B data_smoke_test.py --config configs/hmdb51.json \
  --out validation/my_hmdb51_frames_smoke.json
```

Script dùng checkpoint tạm, xóa sau khi kiểm chứng; không ghi đè output training chính. Accuracy của một smoke episode không phải kết quả benchmark. Cần chạy full training/evaluation để báo cáo chất lượng phương pháp.

## Nguồn mã

Kiến trúc pretrained và baseline theo `TAMT/network/VideoMAE.py`, `TAMT/methods/template.py`, `TAMT/methods/meta_deepbdc.py`; preprocessing theo `TAMT/data/`; recurrence, motion, tube và token selection được gọi từ `ReTHA/retha/retha.py`. Xem README/license của hai repository nguồn khi tái sử dụng hoặc công bố. Thư mục tích hợp phụ thuộc hai repository sibling hiện có; không phải package độc lập với chúng.
