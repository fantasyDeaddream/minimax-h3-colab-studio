# MiniMax-H3 Colab Studio

基于 **Google Colab 单卡高显存 GPU（G4 RTX PRO 6000 Blackwell 96GB / A100 High-RAM 80GB / H100 80GB）** + **`google-colab-cli`** + **FastAPI** 构建的 **MiniMax-H3 原生音视频生成与 4K/60FPS 超分插帧工作台**。

支持在单张 80–96 GB 显存的 Colab GPU 上完整部署原生 BF16 `MiniMaxAI/MiniMax-H3`（33B Omni-Transformer + Qwen3-VL-32B + Visual/Audio VAE），通过随机临时令牌保护的公网 HTTPS 网页端直接进行多模式视频创作、批量“抽卡”、一键二采超分插帧（最高 **2160P 4K @ 60FPS**）以及一键保存到 Google Drive。

---

## 核心特性

### 1. 全模态生视频工作台（FastAPI + 零依赖暗色前端）
- **随机临时令牌鉴权（Token Auth）**：每次启动自动生成 32 位高熵随机令牌，支持登录页输入或一键直达链接（`/?token=...` 登录后自动清除地址栏参数），使用 `HttpOnly Cookie` + `Bearer` 保护所有 API 与视频下载接口。
- **三大原生工作流**：
  - **文生视频（`t2va`）**：纯提示词生成带原生 32 kHz 立体声音轨的视频；
  - **首尾帧 / 关键帧（`fl2va`）**：支持仅首帧、仅尾帧或首尾双帧图像控制；
  - **全能参考 & 视频编辑（`ref2va`）**：支持上传图片（≤9）、源/参考视频（≤3）、参考音频（≤3），自动标注 `<Picture 1>` / `<Video 1>` / `<Audio 1>`、支持调序与点击插入提示词；成品画廊支持**「以此视频编辑」**一键送入 `ref2va` 二次编辑。
- **完整创作参数与批量“抽卡”**：
  - 分辨率：`768p 原生高清` / `480p 快速草稿`（约 2.5× 更快抽卡）
  - 步数档位：`快速预览 (25步)` / `标准均衡 (35步)` / `原生高清 (50步)` + `15–60` 步滑块
  - 6 种画幅：`16:9` / `9:16` / `1:1` / `4:3` / `3:4` / `21:9`（全部严格对齐 32 像素倍数）
  - 5 档时长：`5s (124帧)` / `7s (175帧)` / `10s (243帧)` / `12s (294帧)` / `15s (362帧)`（严格匹配 VAE `17n + 5` 公式）
  - **同配置一次性“抽卡”**：支持 `1–8` 抽排队依次出片，支持随机种子或递增基础种子，实时展示去噪步数进度与中断取消。
- **输出管理**：HTML5 在线带声音播放、一键下载 MP4 到本地、一键保存到 Google Drive（`/MyDrive/MiniMax-H3-outputs/`）、磁盘状态持久化（`studio_state.json`）。

### 2. 二采超分 & 高帧率插帧管线（最高 4K 2160P @ 60FPS）
由于开源版 `MiniMax-H3 Base` 原生写死 **24 FPS**、安全上限 **768p**，工作台内置了独立与联动两套 GPU 后处理增强管线（[studio/postprocess.py](studio/postprocess.py)）：
- **AI 光流插帧**：集成 **Practical-RIFE v4.25**（纯 PyTorch，原生支持任意非整数倍时间步，精准实现 **24 → 30 / 50 / 60 FPS**，内置切镜检测防重影）+ FFmpeg MCI 备选；
- **AI 视频超分**：基于 **`spandrel`** 接入 3 套 **Real-ESRGAN** 官方权重（`anime6B` 动漫二次元 / `x2plus` 写实柔和 2× / `x4plus` 写实影视 4×）+ Lanczos 快速锐化，经超采样抗锯齿输出 **1080P / 1440P (2K) / 2160P (4K)**；
- **零爆盘流式封装**：PyAV 解码 → GPU FP16 推理（≥40 GB 显存自动启用 1536 大瓦片加速）→ 管道直写 FFmpeg H.264 (`yuv420p + faststart`)，**无损保留原始 32 kHz 立体声音轨**。

### 3. 方案 α：177 GB 内存常驻 + 仅热切换单套 Transformer
针对 Colab 单卡高内存机型（167–176 GiB RAM，0 Swap）深度优化：
- **共享 72.4 GB 永驻内存**：`Qwen3-VL-32B`（62.14 GB）+ `Visual VAE`（9.70 GB）+ `Audio VAE`（0.56 GB）仅加载一次并永久常驻物理内存，切换 `FL2VA` ↔ `Ref2VA` 时**不再卸载共享组件**；
- **物理内存主动预热**：启动时按 4KB 页步长将 `safetensors` 的 `mmap` 权重主动刷入物理 RAM（实测命中内存后读取带宽达 **~81 GB/s**，彻底消除首条视频卡在冷读盘的等待）；
- **实时 `Mapped` 内存遥测**：顶部状态栏如实展示 `进程内存 + 模型物理常驻内存 (Mapped) / 总内存`；
- **前台内核保活 + 自动闲置熔断**：[studio/bootstrap_colab.py](studio/bootstrap_colab.py) 像 `gradio.launch()` 一样在前台守护 `FastAPI` + `cloudflared`（避免 Colab 25 分钟空闲内核回收报 `Error 1033`），同时支持 `--idle-shutdown-min`（默认 120 分钟零访问自动释放）。

---

## 系统架构

```mermaid
flowchart LR
    User["浏览器 / 本地终端"] -- "HTTPS + 随机 TOKEN" --> CF["Cloudflare Quick Tunnel"]
    CF --> API["FastAPI Studio (:7860)"]
    subgraph Colab["Google Colab GPU VM (G4 96GB / A100 80GB)"]
        API --> Queue["单卡有序任务队列"]
        Queue --> H3["MiniMax-H3 ModularPipeline\n(方案α: 72.4G共享常驻RAM + 61.7G单分支热切换)"]
        Queue --> Post["后处理增强引擎\n(RIFE v4.25 + Real-ESRGAN Spandrel)"]
        H3 --> Out["MP4 + 32kHz 立体声"]
        Post --> Out
        Out --> Drive["Google Drive (可选一键保存)"]
    end
```

---

## 实测性能基准（Colab G4 · RTX PRO 6000 Blackwell 96GB · 176GB RAM）

| 环节 | 配置 / 任务 | 实测结果 |
| :--- | :--- | :--- |
| **云盘零流量归档** | CPU VM (`0.08` CU/h) 下载双套原生 BF16 (`195.89 GB`, 79 文件) 到 Drive | 全程成功，约 109 分钟，0 本地流量，DriveFS 自动控缓不爆盘 |
| **G4 NVMe 模型拉取** | 8 线程 `hf_xet` 拉取 `FL2VA/T2VA` 单套 (`134.14 GB`) | 约 **~250 MB/s（8–9 分钟）**，比 Drive FUSE 读盘快 3–4× |
| **一采原生视频生成** | `t2va`, `1344×768 (768p)`, 124 帧 (~5.2s), 50 步, 原生 BF16 | 峰值显存 **`70.7 GB / 95 GB`**，GPU 满载 600W，纯生成约 **10–15 分钟** *(建议抽卡用 `480p + 25步` 仅需 ~2–3 分钟)* |
| **二采 2K / 50FPS** | `768p 24FPS` → **`2520×1440 (1440P) @ 50FPS`** *(RIFE v4.25 + anime6B, 1536 大瓦片)* | **`59.1 秒`**，成品 `11.39 MB`，保留立体声音轨 |
| **二采 4K / 60FPS** | `768p 24FPS` → **`3780×2160 (2160P 4K) @ 60FPS`** *(RIFE v4.25 + anime6B)* | **`88.6 秒`**，成品 `22.90 MB`，保留立体声音轨 |

---

## 快速开始

### 前置准备（本地电脑）
1. 拥有可用高显存 GPU（G4 / A100 High-RAM / H100）的 Google Colab 付费/AI Ultra 账号；
2. 安装并授权官方 [google-colab-cli](https://github.com/googlecolab/google-colab-cli)：
   ```bash
   uv tool install google-colab-cli
   colab --auth=oauth2 whoami
   ```

### 一键启动工作台
```bash
# 方式 1（推荐·混合模式）：8 线程高速拉模型到 NVMe（~8 分钟）+ 挂载 Google Drive 供网页一键存成品
python studio/launch_colab_studio.py --model-source hf --mount-drive

# 方式 2（纯无人值守·零弹窗）：不挂载 Google Drive，网页直接下载成品 MP4 到本地
python studio/launch_colab_studio.py --model-source hf

# 方式 3（直读 Drive 模型）：直接挂载读取已存入 Google Drive /MyDrive/MiniMax-H3 的权重
python studio/launch_colab_studio.py --model-source drive --mount-drive

# 使用完毕立刻停机释放 GPU 算力点数
python studio/launch_colab_studio.py --stop
```

启动后终端会打印类似信息，打开链接或输入令牌即可使用：
```text
STUDIO_URL=https://xxxx.trycloudflare.com
STUDIO_TOKEN=<32位随机临时令牌>
STUDIO_LOGIN_URL=https://xxxx.trycloudflare.com/?token=<32位随机临时令牌>
```

### 本地无 GPU 调试 / 界面预览（Mock 模式）
```bash
uv run --with fastapi --with uvicorn --with python-multipart python studio/server.py --mock --port 7860
```

### 附带独立工具脚本
- `download_minimax_h3_to_drive.py`：在 Colab CPU 虚拟机上零本地流量、逐分片带磁盘背压保护地将 `MiniMaxAI/MiniMax-H3` 双套原生 BF16 权重（195.89 GB）同步至 Google Drive。
- `deploy_minimax_h3_g4.py`：无 Web 界面的单脚本命令行推理工具，适合自动化批处理。

---

## 仓库目录结构

```text
.
├── studio/
│   ├── server.py                # FastAPI 后端（随机令牌鉴权、方案α内存常驻热切换、队列与增强 API）
│   ├── postprocess.py           # RIFE v4.25 光流插帧 + Real-ESRGAN (Spandrel) 超分流式管线
│   ├── bootstrap_colab.py       # Colab 云端守护进程（FastAPI + cloudflared 保活与闲置自动退出）
│   ├── launch_colab_studio.py   # 本地一键申请 GPU、装依赖、挂载云盘与拉起工作台脚本
│   └── static/
│       └── index.html           # 零外部 CDN 依赖的单页暗色视频创作工作台前端
├── download_minimax_h3_to_drive.py  # Colab CPU 零本地流量分片下载双模型到 Google Drive
├── deploy_minimax_h3_g4.py          # 单卡命令行推理脚本
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 验证状态说明

为保证公开仓库透明度，当前各模块的实测覆盖情况如下：

| 模块 | 验证级别 | 说明 |
| :--- | :--- | :--- |
| 随机令牌鉴权、文件上传、多抽队列、流式预览、本地下载、一键存 Drive | ✅ **真机实测通过** | 在 Colab G4 公网 HTTPS 隧道下端到端实测通过 |
| 文生视频（`t2va`）原生 BF16 768p/24fps + 立体声 | ✅ **真机实测通过** | 已在 G4 完整生成多条 5s 768p 带音轨成品 |
| 1440P@50FPS & 2160P 4K@60FPS AI 超分插帧（`RIFE v4.25 + Real-ESRGAN`） | ✅ **真机实测通过** | 已在 G4 实测跑通独立与 API 端到端增强并验片 |
| 方案 α（共享 72.4 GB 常驻物理内存 + `FL2VA ↔ Ref2VA` 热切换） | ✅ **真机实测通过** | 已核验 `/proc/meminfo` `Mapped ≈ 124 GiB` 与热切换逻辑 |
| 首尾帧（`fl2va`）与全能参考/视频编辑（`ref2va`）生成推理 | 🧪 **模型加载已真机验证 / 推理接口 Mock 覆盖** | `ref2va` 权重加载及 API/UI 表单均已验证，具体多图/源视频真机生成效果欢迎社区反馈 |
| 前台内核保活（`bootstrap_colab.py` 修复 Error 1033） | 🧪 **静态检查 + 逻辑重构完成** | 针对 Colab 25 分钟空闲内核回收机制重构为前台守护模式，下次启动生效 |

---

## 注意事项与协议
- **算力与合规**：请严格遵守 [Google Colab 服务条款](https://research.google.com/colaboratory/tos_v6.html)——仅将工作台用于个人模型推理实验与临时交互演示，使用完毕务必执行 `--stop` 释放 GPU，避免空挂扣费。
- **许可协议**：本仓库工具代码采用 [MIT License](LICENSE)；MiniMax-H3 模型权重受 [MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) 约束，Real-ESRGAN 与 Practical-RIFE 权重遵循其各自开源协议。
