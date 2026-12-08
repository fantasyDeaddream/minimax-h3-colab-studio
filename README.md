# MiniMax-H3 Colab Studio (Dual-G4 Cluster & Diffusion VSR Edition)

基于 **Google Colab 单/双卡高显存 GPU（RTX PRO 6000 Blackwell G4 95GB / H100 80GB / A100 80GB）** + **`google-colab-cli`** + **FastAPI** + **零媒体流量控制面（Aliyun ECS / 任意轻量 VPS）** 构建的 **MiniMax-H3 原生音视频生成与星光级 4K/60FPS 扩散超分插帧工作台**。

支持在单卡或 24×7 双卡并行集群上完整运行 **FP8 Tensor Core / 原生 BF16 `MiniMaxAI/MiniMax-H3`**（33B Omni-Transformer + Qwen3-VL-32B + Visual/Audio VAE）与 **SeedVR2-7B/3B · FlashVSR+ · Real-ESRGAN · Practical-RIFE v4.25** 超分插帧管线，提供统一永久域名托管工作台、实时双卡可视化监控大屏（`/cluster`）、20 小时自动蓝绿无感热迁移以及兼容官方协议的双 REST API。

---

## 核心特性

### 1. 双卡集群架构：控制面 / 媒体数据面彻底分离（零中转流量）
- **极轻量永久控制面**（[studio/aliyun_portal/portal_server.py](studio/aliyun_portal/portal_server.py)，纯 Python 标准库零依赖、约 18 MB RAM）：
  - 直接在自有永久域名托管工作台前端（`gzip` 约 28 KB + `ETag 304` 缓存）与实时集群监控大屏（`/cluster`、`gzip` 约 12 KB）；
  - 24/7 多槽位并发主动探活 + **亲和优先 + 空闲溢出（Affinity-First + Idle-Spillover）** 智能选卡路由：
    - **卡 A (`slot-a`)** 默认常驻 `FL2VA / T2VA`（文生视频 / 首尾帧主力）；
    - **卡 B (`slot-b`)** 默认常驻 `Ref2VA`（全能参考 / 视频编辑主力）；
    - 双卡均忙时严格各守常驻族**零模型热切换**；单卡空闲（等待 $\le 10$ 分钟）且另一张卡预计排队 $\ge 45$ 分钟时自动**空闲溢出分流**；
    - 二采超分/插帧自动锁定源视频所在槽位（免跨机传片）；单卡离线时无缝回退至另一张在线卡。
- **100% 浏览器直连 Colab 媒体数据面**：
  - 图片/视频上传、3.5s 队列进度轮询、HTML5 视频播放预览、MP4 成品下载全部由浏览器跨域直连目标 Colab 节点（HTTP/2 Cloudflare Tunnel，规避 Colab 容器 UDP 416 KiB QUIC 卡死），**永久域名服务器媒体转发流量恒为 0 B/s**；
  - 同一任务的多张首尾帧或参考素材自动启用**槽位粘性绑定**，避免跨卡引用。

### 2. 双卡实时监控大屏（`/cluster`）与多用户隔离工作台（`/`）
- **可视化集群监控台**（[studio/static/cluster.html](studio/static/cluster.html)）：
  - 实时呈现双卡在线状态、总运行/排队任务、预计清空时间、20h 蓝绿热切换生命周期进度条、阿里云探活 HTTP/2 RTT、实时路由决策预览、近 60 点队列与延迟 SVG 趋势图、蓝绿切换审计记录；
  - 登录后浏览器直连 Colab 展示每张卡的实时 **GPU 显存 VRAM、系统 RAM + 模型常驻内存、NVMe 磁盘可用空间与 Google Drive 自动备份计数**。
- **全模态视频创作工作台**（[studio/static/index.html](studio/static/index.html)）：
  - **TOKEN + 用户名隔离鉴权**（支持中文用户名，`HttpOnly Cookie` + `Bearer` + `X-Studio-User`），多用户队列与成品画廊完全隔离；
  - **三大原生工作流**：文生视频（`t2va`）、首尾帧（`fl2va`）、多模态参考/源视频编辑（`ref2va`，支持图片 ≤9 / 视频 ≤3 / 音频 ≤3，支持成品一键「以此视频编辑」）；
  - 完整参数：`768p / 480p`、`15–60` 步、6 种画幅（`16:9 / 9:16 / 1:1 / 4:3 / 3:4 / 21:9`）、5 档时长（`5s / 7s / 10s / 12s / 15s`）、同配置 `1–8` 抽批量抽卡；
  - 多卡聚合画廊自动按任务 ID 去重，支持取消、删除、复用配置、一键下载与自动备份 Google Drive（`/MyDrive/MiniMax-H3-outputs/<user>/`）。

### 3. 单卡内部智能排队 + 上线自动队列分流
- **单卡智能调度**（[studio/server.py](studio/server.py)）：
  - **超分/插帧优先插队**（免切 H3 大模型权重）；
  - **同族批量聚合 + 防 1-for-1 乒乓**：最多连跑 `burst=5` 个同族任务，以 `max(异族最早提交时间, 进入当前族时间)` 为防饥饿锚点（默认 `2700s / 45m`），杜绝混合积压时来回切模型；
  - **多用户轮转公平（Round-Robin）**：同一族内多用户并发提交时按用户公平交替出片，防止单人刷屏堵死队列；
  - **磁盘 GC 保护**：保护排队中的 `SeedVR2-7B` 等 VSR 权重免被误删。
- **在线无重启队列再均衡（`POST /internal/rebalance_from`）**：
  - 第二张卡上线就绪后，自动从第一张卡云端直拉排队中的 `ref2va` 任务及关联素材并在源卡原子取消（0 重复执行、源卡在跑任务零中断）；若源卡仅积压纯同族任务则自动按 **50/50 尾半切分**实现双卡立即并行提速 2×。

### 4. 星光级开源扩散超分 & AI 光流插帧管线（最高 4K 2160P @ 60FPS）
[studio/postprocess.py](studio/postprocess.py) 支持与 H3 生成串联或 `--mode enhance-only` 独立专机运行：
- **扩散级视频超分**：**SeedVR2-7B** / **SeedVR2-3B**（带 LAB/Wavelet/AdaIN 色彩保真与 0–5.0 锐度调节）、**FlashVSR+** / **FlashVSR+ Turbo**（极速流式 4K）、**Real-ESRGAN**（`x2plus` / `x4plus` / `anime6B`）、`Lanczos`；
- **AI 光流插帧**：**Practical-RIFE v4.25**（原生任意时间步 `24 → 30 / 50 / 60 FPS` + 切镜检测）+ FFmpeg MCI 备选；
- 扩散超分优先在原生 24FPS 下完成再串联 RIFE 插帧，提速 2.5× 并无损保留原始 32 kHz 立体声音轨。

### 5. 24×7 蓝绿 20h 无感滚动守护与 OOM 免疫优化
- **FP8 原生 Tensor Core + Qwen3-VL Early-Exit + 方案 α 内存常驻**：177 GB RAM 常驻 72.4 GB 共享组件，单组件严格卸载策略 + `Qwen3-VL` 第 50 层早退节省 17–25 GiB 显存，彻底杜绝长多模态提示词 OOM；
- **10 天无人值守蓝绿守护进程**（[studio/supervisor_10day.py](studio/supervisor_10day.py)）：
  - 独立 8 分钟后台内核保活线程（`/proc/uptime` 真实计时），防 Colab 25 分钟空闲回收；
  - 3 路仲裁防误杀（本地探活 + 永久控制面视角 + 直连 Colab VM 检查）；
  - 满 20h 自动预热新卡 → 排空 1 个在跑任务 → **异步逐文件免 Cloudflare 524 云端对传**（含 Google Drive 零流量直读捷径）→ 原子切换门户 + 退位墓碑防回退 → 释放旧卡；
  - 遇单账号并发上限（`HTTP 412`）自动触发**兄弟卡托底轮换**（排空并把余量队列迁至兄弟卡再重建，保持网站 100% 在线）。

---

## 系统架构

```mermaid
flowchart LR
    Browser["用户浏览器\n(访问永久域名托管前端 / 与监控台 /cluster)"]
    Portal["永久域名控制面 (Aliyun ECS)\nNginx HTTPS + portal_server.py v2\n仅托管静态页 + 选卡路由 (~200B JSON)\n媒体流量 = 0 B/s"]

    Browser -- "控制面: 登录 / 集群状态 / 选卡路由" --> Portal
    Browser -- "数据面 100% 直连: 上传素材 / 3.5s 轮询 / 视频播放 & 下载" --> SlotA
    Browser -- "数据面 100% 直连: 上传素材 / 3.5s 轮询 / 视频播放 & 下载" --> SlotB

    subgraph ColabCluster["Google Colab Dual-G4 Cluster (2 × 95GB Blackwell)"]
        SlotA["卡 A (slot-a · FL2VA 主力)\nFastAPI + HTTP/2 Tunnel\n智能排队 + 自动 Drive 备份"]
        SlotB["卡 B (slot-b · Ref2VA 主力)\nFastAPI + HTTP/2 Tunnel\n智能排队 + 自动 Drive 备份"]
        SlotA <-- "GCP 云端直传: 20h 蓝绿迁移 & 队列自动分流" --> SlotB
    end

    SlotA -. "20s 轻量心跳" .-> Portal
    SlotB -. "20s 轻量心跳" .-> Portal
```

---

## 快速开始

### 1. 前置准备（本地电脑）
```bash
uv tool install google-colab-cli
colab --auth=oauth2 whoami
```

### 2. 单卡快速启动（开发 / 按需使用）
```bash
# 全能模式（MiniMax-H3 FP8 + SeedVR2/FlashVSR+/Real-ESRGAN + RIFE v4.25 + 双 REST API）
python studio/launch_colab_studio.py --mode full --quant fp8 --model-source hf --mount-drive

# 独立超分插帧专机（跳过 134 GB H3 下载，优先申请 L4/A100 秒启）
python studio/launch_colab_studio.py --mode enhance-only --gpu auto

# 使用完毕立即释放 GPU
python studio/launch_colab_studio.py --stop
```

### 3. 双卡 24×7 蓝绿无人值守模式（推荐生产部署）
1. **部署零流量控制面到自有轻量 ECS / VPS**：将 `studio/aliyun_portal/portal_server.py`、`studio/aliyun_portal/setup_portal.sh`、`studio/aliyun_portal/minimaxh3.battlesc2.top.conf`（按需替换你的域名与 SSL 证书）及 `studio/static/{index.html,cluster.html}` 上传至 `/root/minimaxh3_portal/` 并执行 `bash setup_portal.sh`。
2. **启动双卡独立守护进程**（各自独立终端或 Windows 计划任务）：
   ```bash
   # 卡 A（slot-a · FL2VA 主力 · 20h 自动蓝绿轮换）
   python -u studio/supervisor_10day.py --slot-name slot-a --preload-family fl2va \
     --days 10 --rotate-hours 20 --mode full --quant fp8 --gpu g4 --mount-drive \
     --portal-url "https://<your-portal-domain>" --attach-existing

   # 卡 B（slot-b · Ref2VA 主力 · 上线自动分流卡 A 积压的 ref2va 队列）
   python -u studio/supervisor_10day.py --slot-name slot-b --preload-family ref2va \
     --auto-rebalance-from-slot slot-a --rebalance-family ref2va \
     --days 10 --rotate-hours 20 --mode full --quant fp8 --gpu g4 --mount-drive \
     --portal-url "https://<your-portal-domain>" --attach-existing
   ```
   *(Windows 用户也可直接设置 `PORTAL_URL` 后运行 `studio/start_10day_supervisor.bat` 与 `studio/start_slotb_supervisor.bat`。)*

### 4. 本地直调 REST API / Python SDK（零第三方依赖）
```bash
# 支持传入永久控制面域名（SDK 自动通过 /api/endpoint 发现最优直连 Colab 隧道）
python studio/client_example.py --base-url https://<your-portal-domain> --token <TOKEN> --user alice generate \
  --prompt "电影级写实镜头..." --first-frame keyframe.jpg \
  --duration 10 --resolution 1440P --fps 60 --sr-model seedvr2_7b --out h3_2k60.mp4

python studio/client_example.py --base-url https://<your-portal-domain> --token <TOKEN> --user alice enhance \
  --input raw_clip.mp4 --sr-model seedvr2_7b --target-res 1440p --target-fps 60 --out enhanced_2k60.mp4
```

### 5. 本地无 GPU 调试（Mock 模式）
```bash
uv run --with fastapi --with uvicorn --with python-multipart python studio/server.py --mock --mode full --port 7860
```

---

## 仓库目录结构

```text
.
├── studio/
│   ├── server.py                      # FastAPI 后端（FP8/BF16、双 API、智能排队、云端迁移与队列再均衡）
│   ├── postprocess.py                 # SeedVR2-7B/3B + FlashVSR+ + Real-ESRGAN + RIFE v4.25 流式管线
│   ├── bootstrap_colab.py             # Colab 云端守护（FastAPI + HTTP/2 cloudflared + 20s 门户心跳 + v1-guard）
│   ├── launch_colab_studio.py         # 本地申请 GPU、装依赖、非阻塞挂载 Drive 与拉起云端守护
│   ├── supervisor_10day.py            # 双槽位 20h 蓝绿无感热切换守护进程（含三路仲裁与自动分流）
│   ├── drive_sync_daemon.py           # 零重启轻量 Google Drive 自动备份伴生守护
│   ├── client_example.py              # 零依赖 Python SDK / CLI（支持门户自动发现与直连推理）
│   ├── start_10day_supervisor.bat     # Windows 卡 A 独立守护启动脚本
│   ├── start_slotb_supervisor.bat     # Windows 卡 B 独立守护启动脚本
│   ├── stop_10day_supervisor.bat      # Windows 停止双守护并释放全部 Colab 会话脚本
│   ├── static/
│   │   ├── index.html                 # 零依赖暗色视频创作工作台（支持双卡直连数据面与单卡兼容）
│   │   └── cluster.html               # 双卡集群实时监控大屏（/cluster、SVG 趋势图与直连显存遥测）
│   └── aliyun_portal/
│       ├── portal_server.py           # 零流量多槽位控制面与亲和+溢出路由器（纯 Python 标准库）
│       ├── setup_portal.sh            # ECS 一键部署/升级 systemd + Nginx 脚本
│       └── minimaxh3.battlesc2.top.conf # Nginx HTTPS HTTP/2 反向代理配置模板
├── download_minimax_h3_to_drive.py    # Colab CPU 零本地流量分片下载双模型到 Google Drive
├── deploy_minimax_h3_g4.py            # 单卡命令行推理脚本
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 注意事项与协议
- **安全规范**：所有运行期密钥（`.supervisor_secrets.json`、`.studio_token`、`.portal_secret`）、SSL 证书（`*.pem` / `*.key`）、运行日志与打包产物均已纳入 `.gitignore`，切勿提交至公开仓库。
- **算力与合规**：请严格遵守 [Google Colab 服务条款](https://research.google.com/colaboratory/tos_v6.html)——仅用于个人模型推理实验与交互演示，使用完毕务必及时释放 GPU。
- **许可协议**：本仓库工具代码采用 [MIT License](LICENSE)；MiniMax-H3、SeedVR2、FlashVSR+、Real-ESRGAN 与 Practical-RIFE 模型权重遵循其各自开源/社区许可协议。
