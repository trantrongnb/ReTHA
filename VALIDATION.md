# Kiểm chứng triển khai TAMT + ReTHA

Ngày kiểm chứng: 2026-12-14. Đây là kiểm chứng kỹ thuật; chưa hoàn thành full benchmark training/evaluation.

## Cập nhật 2026-12-15: cấu hình Diving48 MP4 local

`configs/diving48.json` đã trỏ `/hd2/Diving48/rgb` sang `../data/Diving48/extracted/rgb/`, dùng raw-video backend với sampling/augmentation TAMT. Toàn bộ video theo split TAMT đều có file local: base **13.478/36 lớp**, val **1.632/6 lớp**, novel **2.929/6 lớp**, thiếu **0**. CLI `--validate-data` thành công; min videos/class lần lượt 50, 67, 65. Report: [diving48_data_audit.json](validation/diving48_data_audit.json).

Launcher `scripts/train_diving48.sh` đã kiểm tra cú pháp, dùng manta, CUDA device 0, MPS pipe riêng, FP32. Thiết lập đã đối chiếu script Diving48 gốc: 25 epochs, 300 train + 150 validation episodes mỗi epoch, Q=12, LR=1e-3. Test config giữ 2.000 episodes × 3 repetitions; muốn một lần 2.000 episodes thì override `--test-repeats 1` khi evaluate.

Chỉ thay config/launcher/tài liệu; không đổi các core model/runner/data modules. Kiểm tra SHA-256 cho 146 file nguồn của TAMT/ReTHA vẫn không phát hiện thay đổi. Full training chưa được khởi chạy trong bước chuẩn bị.

Chạy full training bằng `bash scripts/train_diving48.sh 5` hoặc `1`; output ở `runs/diving48_video/full/5way_5shot/` hoặc `5way_1shot/`. Smoke test dùng `data_smoke_test.py` trên MP4 thật và checkpoint nguồn thật, chỉ một episode cho mỗi stage/shot, với temporary checkpoints. **Cả 1-shot và 5-shot đã hoàn tất train/val/save-load/evaluate thành công**, 442.380 trainable parameters, loss hữu hạn. Train/val/novel losses lần lượt: K=1 **108,6291 / 76,5770 / 67,5814**; K=5 **71,0539 / 66,0601 / 36,2302**. Report: [diving48_video_smoke.json](validation/diving48_video_smoke.json). Không dùng accuracy/loss của smoke test để báo cáo chất lượng mô hình; checkpoint thử đã xóa theo thiết kế script.

## Cập nhật: UCF101 AVI local sẵn sàng training

Đã ánh xạ config `configs/ucf101.json` tới symlink index `data_indexes/ucf101`, dùng video gốc tại `/home/iec/disk2/TrongTV/Manta/ucf101/{train,val,test}`. Index được tạo bởi `scripts/prepare_ucf101.py`; không sao chép video, không sửa JSON TAMT. Các thư mục nguồn train/val/test chỉ là nơi tìm file; base/val/novel được quyết định theo JSON TAMT.

| Split TAMT | Lớp | AVI tìm được | File thiếu |
|---|---:|---:|---:|
| Base | 70 | 9.154 | 0 |
| Val | 10 | 1.421 | 0 |
| Novel | 21 | 2.745 | 0 |

- `train.py --config configs/ucf101.json --shot 5 --validate-data` đã thành công.
- 3 tests mới của resolver/index đã qua: giữ membership TAMT độc lập vị trí lưu file, lỗi khi thiếu/trùng ứng viên, không ghi đè entry xung đột. Lần chạy: `3 passed in 0.02s`. Các core Python modules không thay đổi trong bước cấu hình UCF101.
- Đã chạy `data_smoke_test.py` trên **AVI thật**, full VideoMAE-S + LoRA/ReTHA, FP32, manta + CUDA/MPS, Q=12. Cả 1-shot và 5-shot hoàn thành 1 episode train, 1 val, checkpoint save/load và 1 novel episode; loss hữu hạn. Checkpoint thử đã xóa theo thiết kế script.
- Train/val/novel losses ở 1-shot: 9.7174 / 2.8609 / 55.4806; ở 5-shot: 4.5485 / 10.4969 / 6.1762. Đây là smoke test một episode, không dùng để kết luận accuracy hay cải thiện phương pháp.
- Report chi tiết: [ucf101_data_index.json](validation/ucf101_data_index.json), [ucf101_video_smoke.json](validation/ucf101_video_smoke.json). Việc đủ file và decode thành công các episode thử không phải kiểm tra decode toàn bộ 13.320 AVI.

Launcher `scripts/train_ucf101.sh` đã kiểm tra cú pháp shell, mặc định Python manta, CUDA device 0, MPS pipe riêng, 25 epochs × (300 train + 150 validation episodes). Người dùng chạy `bash scripts/train_ucf101.sh 5` hoặc `1`. Chưa tự khởi chạy full training trong bước cấu hình.

## Cập nhật: backend JPG HMDB51 được người dùng cho phép

Sau khi người dùng xác nhận dùng frame JPG hiện có, `configs/hmdb51.json` đã chuyển sang `data_format=frames`, root `../data/HMDB51`. Config raw-video cũ được giữ riêng tại `configs/hmdb51_video.json`; không sửa JSON split hoặc mã nguồn hai repository gốc.

- `--validate-data` thành công: base 4.280/4.280, val 1.194/1.194, novel 1.292/1.292 video ID khớp thư mục ảnh; thiếu 0.
- **33 tests passed, 34 warnings in 14.50s**, gồm 20 tests trước và 13 tests mới cho frame sampling, natural sort, lỗi decode, mapping/manifest, spatial augmentation và worker determinism.
- Spatial augmentation trên JPG khớp chính xác `_aug_frame` gốc với cùng seed/input. Temporal sampling được ghi rõ là `JPG-segment-random-16-v1-short-repeat`: không khẳng định tương đương sampling từ raw video.
- Kiểm tra cấu trúc toàn bộ **129.093 JPG bằng `PIL.Image.verify`**, lỗi 0, khoảng 31 giây. Đây là kiểm tra cấu trúc file, không phải decode toàn bộ pixel của mọi ảnh. Report: [hmdb51_jpg_integrity.json](validation/hmdb51_jpg_integrity.json).
- Đã chạy **real-data GPU smoke cho cả K=1 và K=5**, Q=12, full VideoMAE-S + LoRA/ReTHA, 442.380 trainable parameters, môi trường manta và MPS pipe riêng. Mỗi shot gồm 1 episode base training, 1 episode val, save checkpoint, load checkpoint và 1 episode novel evaluation. Tất cả thành công, loss hữu hạn. Checkpoint smoke dùng thư mục tạm và đã xóa; không trộn với checkpoint full training.

| Shot | Train loss | Val loss | Novel loss | Số episode mỗi stage |
|---|---:|---:|---:|---:|
| 1 | 54.9823 | 10.0866 | 24.9228 | 1 |
| 5 | 43.3315 | 20.2765 | 29.4211 | 1 |

Report cấu hình/provenance và kết quả nguyên bản: [hmdb51_frames_smoke.json](validation/hmdb51_frames_smoke.json). Đây không phải ước lượng accuracy benchmark; không suy ra kết luận cải thiện phương pháp từ một episode. Không tự khởi chạy 30-epoch training trong quá trình sửa loader.

2.498 clip có ít hơn 16 JPG vẫn giữ nguyên membership và được lặp frame theo 16 đoạn. Archive `cvpr/data/hmdb51.zip` chứa đúng JPG, không có AVI/MP4. [hmdb51_frame_audit.json](validation/hmdb51_frame_audit.json) ghi các kiểm tra này. Các số liệu về raw-video thiếu ở phần dưới là kiểm chứng ban đầu của backend video, không phải lỗi của config JPG mới.

Chạy full training: `bash scripts/train_hmdb51.sh 5` hoặc `bash scripts/train_hmdb51.sh 1`. Launcher dùng manta/CUDA/MPS và output riêng `runs/hmdb51_frames/`. Baseline TAMT và ReTHA phải cùng backend JPG để so sánh preprocessing nhất quán.

## Kiểm chứng ban đầu với backend video và tensor tổng hợp

## Môi trường

- Python 3.11.15, PyTorch 2.11.0+cu128, môi trường `manta` hiện có.
- GPU NVIDIA GeForce RTX 5090; GPU smoke test FP32, gradient checkpointing bật, query chunk 4.
- CPU tests dùng 2 torch threads và `CUDA_VISIBLE_DEVICES=''`.
- Dùng `CUDA_MPS_PIPE_DIRECTORY=/tmp/tamt_retha_no_mps` cho tiến trình kiểm thử. Probe CUDA với MPS mặc định timeout 25 giây; autograd CPU cũng đã kẹt trước khi cô lập đường dẫn MPS. Không thay đổi dịch vụ hệ thống.

## Kết quả tests

**20 tests đã qua**, gồm một lần chạy suite 16 tests và một lần chạy 4 tests ablation bổ sung:

```text
python -B -m pytest -q --disable-warnings tests
16 passed, 32 warnings in 13.87s

python -B -m pytest -q --disable-warnings \
  tests/test_integration.py::test_ablation_modes_train_only_expected_parameters
4 passed in 0.99s
```

Cả hai lệnh dùng `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, CPU và MPS environment như trên. Warnings là deprecation/registry của mã nguồn timm/torch và thông báo pin-memory trên CPU; không có test bị bỏ qua trong các lần chạy này.

| Kiểm chứng | Kết quả |
|---|---|
| Load checkpoint nguồn thực | Đúng 160 tensor encoder, bỏ 2 tensor classifier nguồn |
| Source encoder equivalence | Tokens và pooled feature khớp **chính xác**, `rtol=atol=0`, với đường pretrained của TAMT khi bỏ target adaptation; LoRA B=0 |
| Baseline HTTN equivalence | Wrapper khớp `MetaDeepBDC.set_forward` gốc trên episode 5-way 1-shot, FP32; CPU test chỉ chuyển lời gọi `.cuda()` thành identity |
| Gradient 1-shot/5-shot | Hữu hạn tới LoRA, alpha, beta; frozen parameters không có grad và không thay đổi sau optimizer step |
| LoRA A/B | B nhận gradient ở bước đầu; A nhận gradient sau khi B được cập nhật |
| Gradient checkpointing | Forward/backward thành công khi bật và tắt; bank không bị dựng lại trong recomputation |
| 1-shot validity guard | Support không có head khi thiếu own-class reference, kể cả sau tube smoothing; push không chọn lớp thiếu tham chiếu |
| Inference | Query permutation equivariance, query-chunk consistency trong sai số float, bank không tồn tại qua episode, eval không có gradient |
| Metrics | Dot product 1-shot; negative squared Euclidean 5-shot |
| Preprocessing | Tensor decode/augmentation bằng chính xác `VideoClsDataset` nguồn với cùng seed trên AVI tổng hợp; video hỏng fail fast |
| Dataset/sampler | Giữ split membership, sampling không hoàn lại, manifest deterministic, từ chối đường dẫn thiếu và manifest không khớp |
| End-to-end CPU | Decode AVI thật qua loader gốc → train 2 epoch nhỏ → checkpoint → interruption/resume → evaluate, cho cả K=1 và K=5 |
| Resume determinism | Toàn bộ tensor model sau resume khớp chạy liên tục, `rtol=atol=0` |
| Worker determinism | Episode và augmentation khớp chính xác giữa 0 và 2 workers |
| Ablation trainability | `full`, `lora_only`, `retha_only`, `frozen` chỉ bật nhóm tham số tương ứng; `frozen` không có computation graph học |

Fixture end-to-end dùng encoder nhỏ và nhiều đường dẫn hardlink tới video tổng hợp trong thư mục tạm, chỉ để kiểm thử plumbing. Fixture không phải dataset split hợp lệ để đo accuracy nghiên cứu. Source parity và GPU smoke bên dưới dùng full-size VideoMAE-S và checkpoint nguồn thật.

## Full-size GPU smoke

Lệnh:

```bash
CUDA_MPS_PIPE_DIRECTORY=/tmp/tamt_retha_no_mps CUDA_VISIBLE_DEVICES=0 \
  /home/iec/disk2/TrongTV/miniconda3/envs/manta/bin/python -B smoke_test.py --query 12
```

Mỗi shot: khởi tạo lại model từ checkpoint nguồn, tạo episode tensor ngẫu nhiên, tính query CE, backward, một bước Adam rồi eval-forward. Assert frozen weights bằng chính xác trước/sau; assert gradients hữu hạn và alpha/beta gradient khác 0.

| Thiết lập | Video/episode | Tham số học | Loss trước step, dữ liệu ngẫu nhiên | Peak allocated CUDA memory |
|---|---:|---:|---:|---:|
| 5-way 1-shot, Q=12 | 65 | 442.380 | 16.3656 | 1.337,3 MiB |
| 5-way 5-shot, Q=12 | 85 | 442.380 | 31.9367 | 1.796,2 MiB |

Chi tiết nguyên bản: [Q=12](validation/gpu_smoke_query12.json), [Q=1](validation/gpu_smoke.json). Peak là `torch.cuda.max_memory_allocated`, không phải tổng VRAM reserved/toàn tiến trình. Không dùng timing smoke làm throughput benchmark vì không gồm decode, data loader hoặc checkpoint I/O và chỉ chạy một bước. Loss ngẫu nhiên không phản ánh chất lượng nhận dạng.

## Tính toàn vẹn của repository nguồn

Đã so SHA-256 trước/sau cho **146 file nguồn/config/tài liệu** trong TAMT và ReTHA: **0 file thay đổi**. Danh sách hash tại [original_integrity.json](validation/original_integrity.json). Phạm vi kiểm tra gồm `.py`, `.sh`, `.md`, `.json`, `.txt`, không gồm binary checkpoint hay `.git`. Các import nguồn tắt bytecode writing.

Checkpoint nguồn đã có được kiểm tra riêng bằng SHA-256:

```text
228b4906e363d141bae2ea9d8edd3845b8002b07da2963c6da817bc6682f2f65
```

## Giới hạn và việc cần có trước benchmark

Với `path_map=[]`, toàn bộ đường dẫn video trong năm bộ filelist hiện không trỏ tới file đọc được tại đường dẫn đó. Điều này không kết luận video không tồn tại ở nơi khác trên máy; cần map đúng tới bản video gốc.

| Dataset | Base videos | Val videos | Novel videos | Trạng thái ở đường dẫn filelist |
|---|---:|---:|---:|---|
| HMDB51 | 4.280 | 1.194 | 1.292 | Chưa tìm thấy |
| UCF101 | 9.154 | 1.421 | 2.745 | Chưa tìm thấy |
| SSv2Full | 67.013 | 1.926 | 2.857 | Chưa tìm thấy |
| Diving48 | 13.478 | 1.632 | 2.929 | Chưa tìm thấy |
| Rareact2 | 3.897 | 638 | 608 | Chưa tìm thấy |

[data_audit.json](validation/data_audit.json) ghi số lớp, số video, min videos/class và SHA-256 từng split. Loader không tự thay raw video bằng frame folder, không đổi SSv2Full thành SSv2Small và không loại bỏ các lớp thiếu dữ liệu.

Chưa xác nhận accuracy, hội tụ dài hạn, độ ổn định qua nhiều training seed hoặc cải thiện so với HTTN. Chưa kiểm thử full training với AMP; chế độ đối chiếu mặc định là FP32. Cần chạy baseline và các mode tích hợp trên cùng manifest/protocol sau khi cấu hình dữ liệu thật.
