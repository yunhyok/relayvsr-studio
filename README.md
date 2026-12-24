# RelayVSR Studio

Windows desktop video upscaler built on **[RelayVSR](https://kopperx.github.io/RelayVSR/)**
(*Large–Small Model Collaboration for Efficient Real-World Video Super-Resolution*,
Wang et al., USTC, arXiv:2609.37850), tuned for NVIDIA RTX 50-series GPUs such as the
RTX 5070 Ti while remaining usable on 8–24 GB RTX 20/30/40 cards.

[한국어 안내는 아래](#한국어)

<p align="center"><img src="relayvsr_studio/app/resources/icon.png" width="96"></p>

## How RelayVSR works (and what this app adds)

RelayVSR is a *streaming* video super-resolution system made of two networks:

* a **large one-step generative keyframe model** (a 5B-parameter Wan 2.2 transformer,
  `wan.safetensors`, 10 GB) that produces a reference latent for every 15th frame, and
* a **lightweight Flash decoder** (32M parameters, `flash.safetensors`) that upscales
  *every* frame while attending to the two surrounding keyframe references plus one
  frame of history ("dual-endpoint conditioning with bounded lookahead").

Because the expensive model only runs on sparse keyframes, RelayVSR reaches 29 FPS at
1080p output on an A100 while using about half the memory of FlashVSR-Tiny.

RelayVSR Studio wraps the official inference code in a Windows application and adds:

| Feature | Why |
|---|---|
| Native **4x** (`kopper/RelayVSR`) and **2x** (`lightx2v/RelayVSR_X2`) checkpoints | 2x is ~3.6x faster for 1080p → 4K |
| **FP8 (E4M3) weight-only storage** of the Wan transformer | 10 GB → 5 GB VRAM, native on Blackwell/Ada |
| **CPU block offload** of the Wan transformer (pinned memory, prefetching) | 8–12 GB GPUs |
| **Spatial tiling** of the keyframe model with parked KV caches | any resolution within a fixed VRAM budget |
| **Triton fused local-attention kernels on Windows** (triton-windows) with an exact **SDPA fallback** | speed with Triton, portability without |
| NVML-based VRAM planner | avoids the silent WDDM system-memory fallback that makes CUDA crawl on Windows |
| PySide6 GUI: queue, drag & drop, before/after previews, progress/ETA/VRAM, Korean/English | |
| **GPU selection** when several NVIDIA cards are installed (GUI and `--gpu`) | run on the card you choose, leave the other one free |
| Encoders: libx264 / libx265 / NVENC (H.264, HEVC, AV1), CRF control | |
| Source audio is copied; codecs MP4 cannot hold (WMA, PCM ...) are converted to AAC | the output never loses its sound silently |
| Display rotation, pixel aspect ratio and colour matrix of the source are honoured; outputs carry BT.709 / BT.601 tags | phone clips stay upright, DVD material keeps its shape, colours match the source in every player |
| Output size presets (native, fit 1080p/1440p/4K, custom width), detail-strength control | |
| Installer that keeps the GUI small; PyTorch CUDA 12.8 + Triton are installed on first run | GitHub release assets stay under 100 MB |

## Requirements

* Windows 10 1809+ / Windows 11, 64-bit
* NVIDIA GPU with a driver supporting CUDA 12.8 (R570+). Tested on an RTX 5070 Ti (16 GB,
  Blackwell sm_120). RTX 20/30/40 series work too (FP8 storage is emulated on pre-Ada GPUs).
* 8 GB VRAM minimum (block offload + tiling), 16 GB recommended, 24 GB for full BF16 quality.
* ~25 GB of free disk: 3.5 GB engine (PyTorch, Triton, FFmpeg via PyAV) + 10 GB per model.
* 16 GB system RAM (32 GB recommended when block offload is used).

## Install

1. Download `RelayVSR-Studio-Setup-<version>.exe` from the
   [Releases](https://github.com/yunhyok/relayvsr-studio/releases) page and run it (no admin
   rights needed; it installs per user).
2. Launch **RelayVSR Studio**. On first start it offers to install the inference engine
   (PyTorch 2.10 CUDA 12.8, triton-windows, PyAV …) into `%LOCALAPPDATA%\RelayVSRStudio\env`.
3. Open **Environment** and download the model(s) you want (4x and/or 2x, ~10 GB each).
   Downloads resume if interrupted; folders can be moved to another drive from the same dialog.
4. Drop videos onto the queue, pick the model and output size, press **Start**.

The queue is remembered: files that are still waiting (or were being processed) when the app
closes are listed again at the next start. Remove them from the list to forget them. **Pause**
halts the running job at the next frame and hands its VRAM back (weights and caches move to system
memory; only the ~0.7 GB CUDA context stays), so other programs can use the GPU. **Resume** first
takes the VRAM back and then continues; if it is not free yet, the job waits until it is.

The app never bundles the model weights; they are downloaded from Hugging Face on demand.

### Several GPUs

When more than one NVIDIA card is installed, a **GPU** list appears above the model selection:
*Auto* (the card CUDA lists first, normally the fastest) or one specific card. The choice is
remembered. Changing it restarts the engine; during a running job it takes effect afterwards. The
engine process is restricted to the chosen card (`CUDA_VISIBLE_DEVICES=GPU-<uuid>`), so the other
card stays completely free, and the VRAM planner reads the free memory of exactly that card.
On the command line use `--gpu <number|UUID>`; `probe` lists the cards with their numbers.

### What happens to the picture and the sound

* **Rotation**: clips recorded upright on a phone are stored sideways with a rotation flag. The
  frames are turned before upscaling and the output is written upright.
* **Pixel aspect ratio**: anamorphic sources (DVD: 720x480 shown as 16:9 or 4:3) keep their shape.
* **Colour**: the source is converted with the matrix it declares (BT.709 for untagged HD, BT.601
  for untagged SD). HD outputs are written as BT.709, SD outputs as BT.601, and tagged accordingly.
  HDR sources (PQ / HLG) are processed as SDR and look flat; a warning is logged.
* **Audio**: all audio streams are copied and kept in sync, also for sources that do not start at
  time zero (`.ts`, `.mts`, `.m2ts`, `.mpg`) and for a frame range. Codecs the output container
  cannot hold in a playable way (WMA, PCM and Vorbis in MP4 ...) are converted to AAC; the job
  result and the log say so. Use an `.mkv` output on the command line to keep such audio untouched.
* If the output file cannot be replaced because another program has it open, the result is saved
  as `name_1.mp4` instead of being lost.

### Scratch disk

By default the video being encoded is written next to the output file, and caches go to the
user profile on the system drive. **Environment → Scratch disk** lets you pick another folder
(for example on a fast SSD with free space). The app then writes everything temporary to
`<folder>\RelayVSR-scratch`:

| Subfolder | Content |
|---|---|
| `encode` | the video while it is being encoded; moved to the output folder when finished |
| `previews` | before/after preview images of the running job |
| `tmp` | `TEMP`/`TMP` of the engine process |
| `triton-cache` | compiled Triton kernels (otherwise `%USERPROFILE%\.triton`) |
| `uv-cache` | package download cache while the engine is installed (deleted afterwards) |

Keep free space of at least the size of the output video on that drive. Leftovers older than a
day are removed at startup. Leave the field empty to return to the default behaviour. On the
command line use `--scratch-dir <folder>` or the `RELAYVSR_SCRATCH` environment variable.

## Which model / settings?

| Input | Target | Model | Typical on RTX 5070 Ti (16 GB) |
|---|---|---|---|
| 480p / 540p | 1080p–2160p | 4x | FP8 weights, full-frame keyframes |
| 720p | 1440p | 2x | FP8, full-frame keyframes |
| 1080p | 4K | 2x | FP8 + 2 keyframe tiles (planner picks automatically) |
| 1080p | 4K | 4x then "Fit 4K" | slower; 4x model computes 4320p internally |

The **Auto** VRAM strategy measures free VRAM with NVML and picks the cheapest configuration
that fits: BF16 → FP8 → FP8 + tiling → + block offload. Override it under *Advanced*.

Performance tips for Blackwell cards: keep Triton enabled (default; the status line shows
`Triton ✓`), close other GPU-heavy applications (on Windows the driver pages CUDA memory to
system RAM instead of failing, which slows inference by 10–100x), and prefer NVENC encoders
for 4K output so encoding never becomes the bottleneck.

## Command line

The managed environment also provides a CLI (useful for scripting):

```bash
%LOCALAPPDATA%\RelayVSRStudio\env\Scripts\python.exe -m relayvsr_studio.cli upscale -i input.mp4 -o output.mp4 --scale 4
```

```bash
python -m relayvsr_studio.cli upscale -i clip.mp4 -o clip_4k.mp4 --scale 2 --codec hevc_nvenc --crf 20 --prefer low_vram
```

Other commands: `probe` (GPUs / encoders / media info as JSON), `download --scale 2|4`,
`gui`. Run `python -m relayvsr_studio.cli upscale -h` for all options (GPU, tiling, FP8, offload,
KV window, keyframe interval, detail strength, frame ranges, image sequences, PNG output).

## Building from source

```bash
git clone https://github.com/yunhyok/relayvsr-studio
cd relayvsr-studio
uv venv .venv --python 3.12 && .venv\Scripts\activate
uv pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements/engine-cu128.txt PySide6-Essentials pytest
python -m relayvsr_studio.cli download --scale 4
python -m relayvsr_studio.app.main        # GUI (uses the current interpreter as engine)
pytest -q                                 # unit tests incl. Triton-vs-SDPA equivalence on GPU
```

The tests run without a GPU: media I/O is exercised with clips generated on the fly, the job
pipeline with a stand-in for the models, and the window (offscreen) against a stand-in engine
process. Tests that need CUDA are skipped on other machines.

Installer: `powershell -ExecutionPolicy Bypass -File installer\build.ps1` (needs Inno Setup 6)
produces `build\installer\RelayVSR-Studio-Setup-<version>.exe`. The GitHub Actions workflow
builds the same artifact for every `v*` tag, after the tests have passed, and starts the frozen
application once without a display (`"RelayVSR Studio.exe" --self-test report.txt`) to catch a
bundle that cannot start.

## Project layout

```
relayvsr_studio/
  engine/            inference engine (worker process)
    models/wan/      one-step Wan keyframe model (official code + backend hooks)
    models/flash/    Flash streaming decoder (official code, 2x/4x geometry)
    backends.py      Triton / tiled-SDPA local attention selection
    quant.py         FP8 weight-only linear layers
    offload.py       CPU block offload with prefetch
    devices.py       GPU enumeration and selection (NVML, CUDA_VISIBLE_DEVICES by UUID)
    gpu.py           GPU detection, NVML memory, VRAM planner, presets
    runtime/         streaming schedule (keyframes + Flash decode), tiling
    media.py         PyAV decode/encode (rotation, aspect, colour), NVENC, audio remux / AAC conversion
    pipeline.py      job orchestration, previews, progress
    worker.py        JSON-lines protocol used by the GUI
  app/               PySide6 GUI (queue, settings, environment dialog, i18n)
  bootstrap/         managed environment (uv) and model downloads
installer/           PyInstaller spec, Inno Setup script, build.ps1
```

## License and credits

RelayVSR Studio is released under the Apache License 2.0. The model code is derived from the
official RelayVSR inference release (Apache-2.0) by Xijun Wang, Xin Li, Zirui Lang, Suhang
Yao, Haoran Li and Zhibo Chen; the SDPA fallback follows LightX2V. See
`THIRD_PARTY_NOTICES.md`. Model weights are published by their authors on Hugging Face
(`kopper/RelayVSR`, `lightx2v/RelayVSR_X2`); check their model cards for usage terms.

```bibtex
@misc{wang2026relayvsr,
  title={RelayVSR: Large-Small Model Collaboration for Efficient Real-World Video Super-Resolution},
  author={Xijun Wang and Xin Li and Zirui Lang and Suhang Yao and Haoran Li and Zhibo Chen},
  year={2026}, eprint={2609.37850}, archivePrefix={arXiv}, primaryClass={cs.CV}
}
```

---

## 한국어

**RelayVSR Studio**는 USTC의 RelayVSR(희소 키프레임을 생성하는 대형 Wan 2.2 모델 + 모든
프레임을 복원하는 경량 Flash 디코더) 논문 구현을 Windows 데스크톱 앱으로 만든 동영상
업스케일러입니다. RTX 5070 Ti(16 GB, Blackwell)에 맞춰 다음을 추가했습니다.

* Wan 트랜스포머 **FP8 가중치 저장**(10 GB → 5 GB), **CPU 블록 오프로드**, **키프레임 타일링**으로
  VRAM 예산 안에서 임의 해상도 처리
* Windows용 **Triton 융합 로컬 어텐션 커널**(triton-windows) + Triton이 없을 때의 정확한 SDPA 대체 경로
* NVML 기반 VRAM 플래너(다른 앱이 VRAM을 쓰는 상황을 반영, WDDM 시스템 메모리 폴백 회피)
* 4배(`kopper/RelayVSR`)·2배(`lightx2v/RelayVSR_X2`) 모델, 출력 크기 프리셋, NVENC 인코딩, 오디오 복사
* 한국어/영어 GUI, 작업 대기열, 드래그 앤 드롭, 입력/출력 미리보기, 진행률·ETA·VRAM 표시
* NVIDIA 카드가 2개 이상이면 **실행할 GPU 선택**(GUI 목록, 명령줄 `--gpu`)
* 원본의 회전 정보·화소 종횡비·색 행렬을 반영하고 출력에 BT.709/BT.601 태그 기록, MP4에 담을 수 없는 오디오는 AAC로 변환

### 설치와 사용

1. [Releases](https://github.com/yunhyok/relayvsr-studio/releases)에서 `RelayVSR-Studio-Setup-<버전>.exe`를 받아 실행합니다(관리자 권한 불필요).
2. 앱을 처음 실행하면 추론 엔진(PyTorch CUDA 12.8 등 약 3.5 GB)을 `%LOCALAPPDATA%\RelayVSRStudio\env`에 설치할지 묻습니다.
3. **환경** 창에서 4배/2배 모델(각 약 10 GB)을 내려받습니다. 폴더는 다른 드라이브로 바꿀 수 있습니다.
4. 동영상을 대기열에 끌어다 놓고 모델과 출력 크기를 고른 뒤 **시작**을 누릅니다.

**대기 목록 기억**: 앱을 닫을 때 아직 대기 중이거나 처리 중이던 파일은 다음 실행 때 목록에 다시
나타납니다. 목록에서 제거하면 기억에서도 지워집니다. **일시 정지**는 실행 중인 작업을 다음 프레임에서
멈추고 VRAM을 반납합니다(가중치와 캐시를 시스템 메모리로 옮기며, 약 0.7 GB의 CUDA 컨텍스트만 남습니다).
**계속**을 누르면 VRAM을 먼저 다시 확보한 뒤 이어서 진행하고, 아직 비어 있지 않으면 빌 때까지 기다립니다.

**스크래치 디스크**: **환경** 창의 *스크래치 디스크*에서 폴더를 지정하면 인코딩 중인 동영상,
미리보기 이미지, 임시 파일, Triton 커널 캐시, 엔진 설치용 다운로드 캐시를 모두
`<폴더>\RelayVSR-scratch` 아래에 기록합니다. 완성된 동영상은 출력 폴더로 옮겨집니다. 시스템
드라이브 여유 공간이 부족할 때 다른 드라이브를 지정하세요. 비워 두면 기존 방식(출력 파일 옆,
사용자 프로필)으로 동작합니다. 명령줄에서는 `--scratch-dir` 또는 환경 변수 `RELAYVSR_SCRATCH`를 씁니다.

**GPU 선택**: NVIDIA 카드가 2개 이상 설치되어 있으면 모델 선택 위에 *GPU* 목록이 나타납니다.
*자동*(CUDA가 첫 번째로 보는 카드, 보통 가장 빠른 카드) 또는 특정 카드를 고를 수 있고 선택은
저장됩니다. 바꾸면 엔진을 다시 시작하며, 작업 중이면 현재 작업이 끝난 뒤 적용됩니다. 엔진
프로세스는 고른 카드만 보도록 제한되므로(`CUDA_VISIBLE_DEVICES=GPU-<uuid>`) 다른 카드는 전혀
쓰지 않고, VRAM 플래너도 그 카드의 여유 메모리를 읽습니다. 명령줄에서는 `--gpu <번호|UUID>`를
쓰고, 번호는 `probe` 명령의 `gpus` 목록에서 확인합니다.

**화면과 소리 처리**: 세로로 찍은 휴대폰 영상은 회전 정보대로 세워서 처리하고, 아나모픽
원본(DVD 등)은 화소 종횡비를 유지합니다. 색은 원본이 선언한 행렬(태그가 없으면 HD는 BT.709,
SD는 BT.601)로 변환하고, 출력은 HD면 BT.709, SD면 BT.601로 기록하며 태그를 답니다. 오디오는
모든 스트림을 싱크를 맞춰 복사하며(`.ts`/`.mts`/`.m2ts`/`.mpg`처럼 시작 시각이 0이 아닌 원본과
프레임 범위 지정 포함), MP4에 재생 가능한 형태로 담을 수 없는 코덱(WMA, PCM, Vorbis 등)은 AAC로
변환하고 그 사실을 결과와 로그에 표시합니다. 출력 파일이 다른 프로그램에서 열려 있어 바꿀 수
없으면 결과를 버리지 않고 `이름_1.mp4`로 저장합니다.

권장: 480p→1080p/4K는 4배 모델, 720p→1440p와 1080p→4K는 2배 모델. VRAM 전략은 **자동**이
가장 안전하며, 고급 옵션에서 FP8/BF16, 타일링, 오프로드, Triton/SDPA, 키프레임 간격 등을 바꿀 수 있습니다.
Windows에서는 다른 프로그램이 VRAM을 많이 쓰면 CUDA가 시스템 메모리로 넘쳐 매우 느려지므로,
업스케일 중에는 GPU를 쓰는 다른 앱(LLM 서버, 게임 등)을 닫는 것이 좋습니다.
