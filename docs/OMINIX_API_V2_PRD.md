# OminiX-API v2 需求规格与目标架构（PRD & Architecture Spec）

> **定位**：面向云边异构 AI 集群的统一推理控制面、**广域 KDN（KV-Cache Delivery Network）编排中枢**与 **Agent-Native AIOps 平台**。
> **生态边界**：协议层对齐公开的 [`OASP-SDK`](https://github.com/OminiX-ai/OASP-SDK-rs)，跨架构 KV 数据面复用私仓 [`LMKDN`](https://github.com/OminiX-ai/LMKDN)（`lmkdn` crate），监控前端采用**独立前端仓库**，内置运维自愈闭环基于 **`octos`** 驱动集群自身模型（如 Qwen4 / DeepSeek）。

---

## 0. 总体目标架构

```mermaid
flowchart TB
    subgraph Clients["上层调用与运维入口"]
        Agent["Agent / 应用客户端 (octos, IDE, Web, OASP-SDK)"]
        Dash["全局监控 Dashboard & 可视化 AIOps (独立前端仓库)"]
        OpsAgent["内置 octos 自主运维循环 (调集群 Qwen4/DeepSeek 自愈)"]
    end

    subgraph ControlPlane["OminiX-API v2 统一控制面"]
        FE["协议前端层: OpenAI (Chat/Responses/Audio/Images) · Realtime H3 WS · OASP/1.0 WS+UDS"]
        REG["全局节点与拓扑注册中心: Discovery · Join · Heartbeat · Drain · Leave"]
        SCH["统一调度与按需装载器: Multi-Model Placement · On-Demand Load/Evict · OASP Priority/Group"]
        KDN["KDN 编排中枢 (接入 LMKDN): KV Directory · Prefill-as-a-Service · Origin Shield"]
        TEL["全栈 Telemetry 引擎: Prometheus · OTel · OASP engine/state · 异常检测"]
        OPS["AIOps 执行与护栏引擎: Typed Ops Tools · 审批/熔断/回滚 · 审计日志"]
    end

    subgraph Fleet["全球 / 多机房异构算力池 (每机运行 ominix-node)"]
        N1["昇腾 910B Pod (1-4机 EP8/16/32)\nDeepSeek · Mistral 5 · Origin Prefill"]
        N2["边缘 Mac Studio 池 (MLX)\nDeepSeek/Qwen4 Edge Decode · H3 · ASR/TTS/OCR"]
        N3["NVIDIA CUDA 池 (OminiX-CUDA/vLLM/SGLang)\nLLM · VLM · Image Gen"]
        L3["L3 广域对象存储 Origin Shield\n(S3 / R2 / OSS LMKDN001 分块)"]
    end

    Agent --> FE
    Dash --> TEL
    Dash --> REG
    OpsAgent --> OPS
    OPS --> SCH
    OPS --> REG
    OPS --> TEL

    FE --> SCH
    SCH --> KDN
    SCH --> REG
    KDN <--> L3
    REG <--> N1
    REG <--> N2
    REG <--> N3
    KDN <--> N1
    KDN <--> N2
    KDN <--> N3
```

---

## 1. 七大核心需求规格拆解（现状盘点 → 目标能力 → 验收标准）

### 需求 1：多模态、多模型混推（Multi-Model & Multi-Modal Co-Serving）
- **覆盖模型家族**：
  - **大语言 / 推理 / 多模态 LLM**：DeepSeek-V4.1-Flash（含原生 Vision）、Mistral 5 Flash（422B）、Qwen4-35B-A3B、GLM-5.3 等。
  - **语音与实时全双工**：ASR（流式/离线识别）、TTS（流式合成、WS TTS）、**OminiX-H3**（双工实时语音交互，对抖动极度敏感）。
  - **视觉与文档**：OCR、VLM（图文理解）、Image Generation（文生图/编辑）。
- **核心设计要求**：
  1. **统一模型目录（`ModelCatalog`）与能力标签（`ModelCapabilities`）**：每个模型声明 `modality`（`llm | vlm | ocr | asr | tts | realtime_h3 | image_gen`）、`context_length`、`vision`、`kdn_profile_id`、`memory_footprint_gb`、`latency_class`（`realtime < 50ms | interactive | batch`）、`supported_arch`（`ascend | mlx | cuda | cpu`）。
  2. **QoS 与干扰隔离（Co-Location Isolation）**：
     - 实时语音（H3 / 流式 ASR / TTS）划为最高 QoS 槽位与专用资源预留，防止批量长上下文 Prefill 挤爆统一内存带宽（如 Mac Studio 上 Qwen4/H3 与 DeepSeek 混布时触发限流或弹性迁移）。
     - 同一物理节点上允许「小模型常驻（ASR/TTS/OCR/H3）+ 大模型按需/分片」混推，精确核算 `wired_mem + kv_budget + headroom_safety_floor`（防止 macOS Watchdog 重启或 NPU HBM OOM）。
  3. **统一外部接口**：单端口/单域名同时暴露 `/v1/chat/completions`、`/v1/responses`、`/v1/audio/{transcriptions,speech}`、`/v1/images/*`、`/v1/realtime`（H3）、`/v1/oasp/ws`，调用方仅靠 `model` 字段透明路由。

---

### 需求 2：按需加载与弹性装载（On-Demand Load / Unload & Elastic Placement）
- **核心场景**：集群磁盘存有十余个模型（如 910B 的 `/data/models/` 已同时存 DeepSeek-V4.1-Flash 380GB + Mistral 5 241GB，Mac Studio 存 Qwen4/H3/OCR/ASR/TTS），但显存/内存无法同时全量常驻。
- **核心设计要求**：
  1. **三态模型生命周期**：`Cold（仅磁盘存在）` ↔ `Warming（加载中，合并并发冷启动请求防惊群 Single-Flight）` ↔ `Ready（可服务）` ↔ `Draining（停止新流、等待在途请求完成）` → `Unloaded`。
  2. **Placement 求解器（基于硬件画像）**：收到冷模型请求时，调度器按以下打分自动挑选最佳节点/Pod：
     - 硬件兼容性（`supported_arch`、`min_npus`、`ParallelPlan` 合法性）
     - 本地磁盘是否已有权重（优先免拉取；可选自动触发后台分发/P2P 同步）
     - 剩余可用内存/HBM，以及驱逐成本最低的受害者副本集合（优先驱逐 **空闲超时 > 无 OASP Pin > 低优先级 > 小重新加载耗时** 的副本）
  3. **防抖与保活策略（Anti-Thrashing）**：
     - 每个模型可配 `min_replicas`（如核心模型常驻 1 副本）、`idle_ttl_sec`（空闲自动卸载）、`min_residency_sec`（刚加载完至少驻留 N 分钟防抖动）以及 `pinned_protection`（持有活跃 OASP Pin 的节点默认不驱逐，除非高优先级抢占）。
  4. **优雅冷启动体验**：加载期间在 OASP 推送 `task.queued` + `model_loading_progress` 事件，避免客户端误判超时。

---

### 需求 3：异构推理 + 广域 KDN（Prefill-as-a-Service & Distributed Heterogeneous KDN）
- **底层依赖**：直接接入私仓 **`LMKDN`（`lmkdn` crate）**，消除 `OminiX-API` 内两套割裂路由器（合并 `cluster/router.rs` 与 `engines/ascend_cluster.rs` / `sglang.rs`）。
- **核心设计要求**：
  1. **统一异构路由表**：昇腾 910B（任意 `1/2/4/8` 机 `ParallelPlan` Pod）、边缘 Mac Studio（MLX）、CUDA 节点（OminiX-CUDA / vLLM / SGLang）全部注册为带角色标签（`OriginPrefill | EdgeDecode | Colocated`）的 `BackendReplica`。
  2. **全局 KV 目录与 4 级路由**：
     - 周期拉取全网所有节点的 `lmkdn::KvDirectorySnapshot`（`/v1/oasp/kv/directory`）。
     - 路由顺序：**OASP 强粘性（`ctx_id` 属主） → 实时 KV 目录最长前缀命中 → 一致性哈希（HRW） → 最小健康负载（自动剔除 `unhealthy` 节点）**。
  3. **Prefill-as-a-Service 自动编排**：
     - 调用 `lmkdn::PrefillTransferPlan::decide()`，结合实测链路带宽、RTT 与冷前缀长度：
       - 短请求（如 `< 8K`）或边缘已有温缓存 → 留在边缘 Mac Studio 直接处理；
       - 长上下文冷启动（如 `≥ 8K` 且链路 `≥ 2.5–10 Gbps`）→ 调度至高算力 **910B/CUDA Prefill Origin**，按 `TransferPolicy`（`FullLossless` / `ElideSwaTailLossless` / `AsymmetricWan`）边 chunked-prefill 边推送 `LMKDN001` 分块（`NVFP4/MXFP4` 0-bit 无损 + 分面熵编码 + 剥离 SWA 尾块 `SwaRecomputeHint`）给选定边缘 Decode 节点接管多轮生成。
  4. **L3 广域回源（Origin Shield）**：支持把高复用公共前缀（如大型代码库、系统提示、高频文档/图像）异步落入 S3/R2/OSS，任意新加入的边缘 PoP 可直接拉取复温。

---

### 需求 4：100% 支持 OASP/1.0 全部调度原语
- **协议对齐**：与 [`OASP-SDK`](https://github.com/OminiX-ai/OASP-SDK-rs) 共享同一份协议定义，零分叉、零降级。
- **完整原语矩阵**：
  - **双传输通道**：WebSocket (`/v1/oasp/ws`) + Unix Domain Socket (`unix://~/.ominix/oasp.sock`) 全双工多路复用。
  - **会话与上下文树**：`oasp/hello`、`ctx.fork`（含 `warm="eager"` 预热与跨节点 KDN 复温）、`ctx.inspect`、`ctx.pin` / `ctx.unpin`（透传至底层物理块管理器或 L1.5/L2 KDN）、`ctx.hint`（`tool_wait` / `prefetch`，零 RTT 通知）、`ctx.drop`（单节点或 `cascade` 级联）。
  - **任务与精细调度**：`task.submit`（Delta 增量消息、多模态 image_url、结构化输出）、`task.reprioritize`（动态调优优先级）、`task.cancel`、`task.attach`（断线重连续收）、全量 `task/event` 状态流与 §13 标准错误码（含 `overloaded_shed`、`context_window_exceeded`、`preempted_unrecoverable`）。
  - **并行任务组（Agent Fan-out 核心）**：`group.create`（`all` / `quorum(k)` / `race` 协同取消）、`group.seal`、`group.status`、`group.cancel`、`group/event` 流。
  - **多租户与配额护栏**：按 `x-ominix-principal` 与 `x-ominix-max-priority` 实施优先级封顶、并发配额与公平排队。

---

### 需求 5：全栈丰富的 Telemetry（可观测性体系）
构建四层统一指标、事件与追踪数据流，同时暴露 **Prometheus `/metrics`**、**OpenTelemetry (OTLP)**、**OASP `engine/state` & `kv/residency` 推送流** 以及 **结构化事件总线（供 Dashboard 与 Ops Agent 消费）**：

| 层级 | 核心采集指标 |
|---|---|
| **L1 硬件与互联层** | 每卡 HBM / 统一内存已用与安全余量、AI Core / GPU / CPU 利用率、功耗/温度、机内 HCCS/TB5 及跨机 RoCE/WAN 实测带宽与 RTT、丢包/重传 |
| **L2 推理引擎层** | 按模型/副本的 TTFT / ITL / E2E（P50/P95/P99）、Prefill 与 Decode `tok/s`、在途/排队请求数、DSpark 投机接受率（`tok/step`）、KV 抢占与 OOM 次数、模型冷加载耗时 |
| **L3 KDN 缓存层** | L1 / L1.5 / L2 / L3 分层命中率与命中 Token 数、OASP Pin 块占比与驱逐统计、跨节点 KV 传输吞吐 / 压缩比 / 去重节省字节、SWA 本地重算耗时 |
| **L4 业务与 Agent 层** | 按模型 / Principal / Session 的请求量、错误码分布（超时/截断/背压）、多轮工具等待时长占比、Group 扇出完成率、成本与能效比（`tok/J` 或 `tok/$/s`） |

---

### 需求 6：全局节点视图、自动发现、动态 Join / Leave
彻底告别静态 `UPSTREAMS` 环境变量和写死的 `8x910B / 2x8x910B` 枚举：

1. **轻量节点代理（`ominix-node`）**：部署在每台物理机（昇腾服务器、Mac Studio、CUDA 服务器）上，启动时自动探查：
   - 硬件指纹（芯片型号 `910B1 / M3 Ultra / M5 Ultra / H100`、卡数、HBM/RAM、NVMe 容量、网卡 IP/带宽）
   - 本地磁盘已缓存的可用模型清单与 SHA-256 指纹
   - 可运行引擎清单（`dsv41-ascend-serve`、`dsv41-mlx`、`ominix-h3`、`asr/tts/ocr` 等）
2. **多模式 Discovery & 安全 Join**：
   - **同局域网**：支持 mDNS / UDP 广播自动发现控制面；
   - **跨机房 / 广域网**：通过控制面注册地址 + 签发 Token / mTLS（可走直连、FRP STCP 或 Tailscale）自动向控制面 `POST /v1/cluster/nodes/join` 注册并建立双向心跳/控制长连。
   - **多卡 / 多机 Pod 自组装**：支持把多台高速 RoCE 互联的 910B 机器自动聚合成一个逻辑 **EP16 / EP32 Pod**（通过 `roce_fabric_id` 标签识别同一 RoCE 域）。
3. **全局实时视图（Global Cluster Topology Graph）**：维护带单调递增 `cluster_epoch` 的强一致拓扑图：节点状态（`Joining → Ready → Cordoned → Draining → Offline`）、节点间实测链路矩阵（带宽/RTT）、每个节点上正在跑和磁盘已备的模型列表。
4. **优雅 Leave 与故障自愈**：
   - **计划下线（`drain` → `leave`）**：标记节点 `Cordoned`（不再派新请求）→ 等待在途请求结束 → 将其持有高价值 Pinned KV 异步转储至 L3 或邻居节点 → 安全卸载进程并退出集群。
   - **非计划失联**：心跳超时（如 3 个周期）自动摘除路由表、触发 OASP `preempted` 通知与异地重路由，恢复上线后自动 `re-join` 并同步最新 `KvDirectorySnapshot`。

---

### 需求 7：全局监控 Dashboard + 可视化 AIOps + 深度整合 Agent 自动运维

#### 7.1 全局监控 Dashboard（独立前端仓库 + `OminiX-API` 版本化管理 API）
- **前后端彻底解耦**：Web Dashboard 放在**独立前端仓库**（如 `OminiX-Console` / `OminiX-Dashboard`），通过 `OminiX-API` 暴露的版本化控制面 REST + WebSocket 实时流（`/v1/ops/topology/stream`、`/v1/ops/telemetry/stream`、`/v1/ops/incidents`、`/v1/ops/approvals`）驱动，避免前端构建耦合 Rust 后端发布。
1. **全局拓扑与算力地图**：交互式可视化展示所有在线节点（910B RoCE Pod、Mac Studio 集群、CUDA 节点、L3 Shield）、节点间实测链路延迟/带宽、每台机器 HBM/RAM/算力负载灯与健康状态。
2. **多模型热力与装载视图**：一屏看清所有模型处于 `Ready / Warming / Cold` 的分布位置，支持鼠标点选触发手动 Load / Unload / Rebalance / Drain。
3. **KDN 缓存与流量流向图**：实时展示 L1→L3 分层命中率、Pin 占用水位、910B Origin → 边缘 Mac Studio 的 KV 传输流量与去重节省比例。
4. **请求与 OASP 会话追踪器**：按 `session_id` / `ctx_id` / `group_id` 下钻查看每一轮 TTFT、缓存命中、抢占、工具等待与错误原因。

#### 7.2 深度整合 Agent 自动运维（内置基于 `octos` 的轻量自主运维闭环）
在 `OminiX-API` 内部嵌入一个轻量自主运维循环（`OpsLoop`，直接复用 **`octos`** Agent 运行时 + 本地 UDS OASP 通道），调用集群自身的健康模型（默认路由优先 `Qwen4-35B-A3B` 做秒级日常诊断，复杂根因自动升级 `DeepSeek-V4.1-Flash`，并带多节点模型容灾回退确保某节点宕机时运维循环仍可工作）：

1. **控制面能力全面工具化（Typed Ops Tools / MCP & OASP 原生暴露）**：
   - **只读诊断类（Tier 0，无条件自动执行）**：`cluster.topology`, `metrics.query`, `logs.tail`, `node.inspect_hardware`, `kdn.trace_miss`, `request.diagnose_slow_ttft`, `network.probe_link`
   - **低风险自愈类（Tier 1，策略允许下自动执行 + 自动验证）**：`model.scale_up/down`, `model.load_on_node`, `router.shift_traffic`, `kdn.evict_cold_chunks`, `node.cordon`, `worker.restart_unhealthy`
   - **高危变更类（Tier 2，需人工审批 / 双重确认 + 自动回滚快照）**：`node.drain_and_leave`, `pod.switch_parallel_plan`（如 `EP16 DP2 ↔ DP4`）, `cluster.upgrade_binary`, `config.mutate_global_policy`
2. **事件驱动自愈闭环（Detect → Diagnose → Plan → Act → Verify → Postmortem）**：
   - 当 Telemetry 触发异常事件（例如：某节点 HBM 逼近 OOM / 某 910B RoCE 丢包导致 P99 飙升 / Mac Studio 内存压力触发 `elevated` / 某模型排队积压 / 节点心跳失联 / 精度漂移告警）：
   - 运维 Agent 自动拉取关联指标、最近日志与拓扑上下文，给出**可视化根因诊断卡片 + 修复方案**；
   - 对 Tier 1 动作在护栏内自动执行并在 60 秒内校验指标是否恢复（未恢复或恶化则**自动回滚**），对 Tier 2 动作在 Dashboard 弹出带影响评估的「一键批准」卡片；
   - 每次处置自动沉淀为结构化故障复盘（Incident Timeline + 审计日志）。
3. **内置运维对话与自然语言编排**：管理员可在 Dashboard 直接用自然语言指挥（例如：*“把 Mistral 5 按需加载到 2 号 910B Pod，把 Qwen4 和 H3 固定在 ms003，并检查最近 1 小时为什么 TB2.1 出现了 3 次超时”*），Agent 自动翻译为带 Dry-Run 预检的编排计划并执行。

---

## 2. 现有 `OminiX-API` 盘点与差距矩阵

| 需求域 | 现有 `OminiX-API` 已有基础 | 关键缺口（本次重构核心） |
|---|---|---|
| **1. 多模型混推** | 已有独立 `llm/vlm/asr/tts/image/ws_tts` handler | 缺统一 `ModelCatalog`、缺少 H3/OCR 统一纳管、缺混部资源与 QoS 带宽隔离 |
| **2. 按需加载** | `cluster/scheduler.rs` 已有 Mac 集群基础启停与优先级抢占 | 仅覆盖 Mac 集群，未覆盖 910B/CUDA；缺 Single-Flight 防惊群、磁盘模型自动感知与防抖策略 |
| **3. 异构 + KDN** | 已有 `/v1/oasp/kv/directory` 雏形与 `2node-pd` 枚举占位 | 4 套后端路由器割裂；未接入 `LMKDN`；未实现 910B ↔ Mac Studio P/D 编排与 L3 回源 |
| **4. 100% OASP** | `handlers/oasp.rs`（4,096 行）已覆盖大部分原语 | 代码高度膨胀且硬编码后端分支；需拆模块并 100% 对齐 `OASP-SDK` 类型 |
| **5. 丰富 Telemetry** | 已有 `/metrics` 与基础 `engine/state` | 缺少 KDN 分层指标、跨节点链路探测指标、OTel Trace 与统一异常事件总线 |
| **6. 节点发现/Join/Leave** | 已有 `ominix-node` (`node_agent.rs`) 原型 | 节点列表仍靠静态配置；缺动态 Join/Leave、RoCE Pod 聚合、优雅 Drain 与自动健康摘除 |
| **7. Dashboard + Agent AIOps** | 无内置全局控制台与 Ops Agent 闭环 | 全新模块：Web Dashboard + 分级护栏 Ops Toolset + 事件驱动自愈 Agent |

---

## 3. 建议分阶段实施路线（平滑演进，不中断线上服务）

| 阶段 | 核心交付物 | 关键验收里程碑 |
|---|---|---|
| **Phase 1：控制面骨架统一（架构去债）** | 抽 `InferenceBackend` trait + `ModelCatalog` + 统一 `KdnRouter`；合并 `ascend_cluster.rs`/`sglang.rs`/`cluster/router.rs`；拆 `handlers/oasp/` 并对齐 `OASP-SDK` | 零 `if ascend / else sglang` 入口分支；单端口混推 DeepSeek(含Vision)+Qwen4+ASR/TTS/OCR/H3；故障副本自动摘除 |
| **Phase 2：全局节点动态生命周期 + 按需加载** | 升级 `ominix-node` 支持 Discovery/Join/Heartbeat/Drain/Leave 与磁盘模型自动扫描；上线 Placement 求解器与 Single-Flight 按需 Load/Unload | 新增 910B / Mac Studio 零改配置自动入网；冷模型首请求自动拉起，空闲自动卸载回收显存 |
| **Phase 3：接入 `LMKDN`（云边异构 KDN）** | 接入私仓 `lmkdn`；打通 910B `KvDeviceBridge` + MLX `KvDeviceBridge` + `PrefillTransferPlan` + L3 S3/R2 Origin Shield | 10GbE 下跑通 910B Prefill → Mac Studio Decode 端到端链路与 cross-backend 精度校验 |
| **Phase 4：全栈 Telemetry + 独立 Dashboard + 内置 `octos` AIOps** | 统一 Prometheus/OTel/Ops API 事件流；对接独立前端仓库 Dashboard；内置 `octos` 自主运维循环（调用集群 Qwen4/DeepSeek）与分级护栏 Ops Tools | Dashboard 实时可视全网；模拟节点掉线/HBM 高压/尾延迟异常，内置 `octos` 运维闭环自动完成定位→恢复→回滚校验→复盘 |
