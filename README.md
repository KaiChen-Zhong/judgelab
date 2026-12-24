# ⚖️ JudgeLab v0.2 —— 生产级 LLM-as-a-Judge 一致性校准、偏差治理与灰度上线平台

> 回答 AI Agent 评测领域最核心的工程与统计学问题：**“谁来评判裁判（Who Judges the Judge）”**。
> 已在 **阿里云百炼（DashScope）真实大模型（`deepseek-v4.1-flash` / `qwen-flash` / `qwen-plus`）** 与 **公开权威人类标注基准（`nvidia/HelpSteer2`、`lmsys/mt_bench_human_judgments`、`allenai/reward-bench`）** 上完成全链路端到端实测，并与项目 1 [agentbench-lite](../agentbench-lite) 完成代码级联动。

---

## 一、系统架构

```mermaid
flowchart TB
    subgraph Data["1. 真实公开基准与 Rubric 治理层"]
        PUB["公开人类标注基准<br/>nvidia/HelpSteer2 · lmsys/MT-Bench · RewardBench"]
        GS["Golden Set 管理 + Label Studio 双向适配"]
        RUB["Rubric Studio (YAML + SQLite)<br/>自动生成 → 静态 Linter → 审核版本化 → Checklist 原子分解 + Critical 否决"]
    end

    subgraph Runtime["2. 生产并发执行内核 & 三级级联层"]
        EXEC["BatchExecutor 并发内核<br/>Semaphore 并发池 · TokenBucket 限流 · SHA-256 缓存 · Checkpoint 续跑 · DLQ 死信队列"]
        PROV["统一 Provider 层<br/>DashScope (deepseek-v4.1-flash / qwen-flash / qwen-plus) · vLLM · Ollama · 本地模拟器"]
        T1["Tier-1 轻量 Judge (qwen-flash)<br/>logprob + Rubric 矛盾检测 + Platt 校准"]
        T2["Tier-2 强 Judge (deepseek-v4.1-flash)<br/>+ Stage-2 样本外尺度校准 (ScoreScaleCalibrator)"]
        T3["Tier-3 HITL 人工审核队列<br/>(Web 在线裁决 + Golden Set 回流)"]
    end

    subgraph Governance["3. 偏差消除、灰度上线与可观测层"]
        BIAS["偏差引擎<br/>双序位置消除 (McNemar) | 5-Fold 样本外长度去偏 | 跨家族异源陪审团"]
        SHADOW["Shadow Mode 旁路灰度<br/>门禁翻转影响 + P95 延迟 + PROMOTE/REJECT 建议"]
        DRIFT["双模漂移监控<br/>Golden Set 回归 (KS/PSI) + 线上无标注流量置信度/升级率漂移"]
        OBS["CI 回归门禁 + Prometheus /metrics + Web 控制台 + AgentBench-Lite Layer-4 对接"]
    end

    PUB --> GS
    RUB --> EXEC
    PROV --> EXEC --> T1
    T1 -->|"高置信无矛盾直通"| BIAS
    T1 -->|"低置信 / Checklist矛盾 / 解析失败"| T2
    T2 -->|"仍低置信 / 冲突"| T3
    T3 -->|"人工裁决回流"| GS
    GS --> BIAS --> SHADOW --> OBS
    GS --> DRIFT --> OBS
```

---

## 二、真实大模型 + 公开人类标注基准实测结果（阿里云百炼 DashScope）

> **实验真实性说明**：以下全部数据均由 [run_live_benchmark.py](benchmarks/run_live_benchmark.py) 与 [enrich_live_report.py](benchmarks/enrich_live_report.py) 真实调用阿里云百炼 API（`deepseek-v4.1-flash`、`qwen-flash`、`qwen-plus`，开启真实 `logprobs=True` 与 `response_format=json_object`），在公开人类标注集上**严格按 Dev（40 条）拟合、Held-out Test（108 条）样本外评估**跑出，总 API 成本约 **\$0.12 USD**。
> 原始实验 JSON 见 [live_benchmark_report.json](benchmarks/results/live_benchmark_report.json)，真实 Bad Case 与大模型原始推理过程对比见 [live_bad_case_analysis.md](benchmarks/results/live_bad_case_analysis.md)。

### 1. 两阶段校准实测（`nvidia/HelpSteer2` 独立测试集 `n=108`，Dev `n=40`）

| 评测阶段（真实 API + 真实人类标注） | Quadratic Cohen's κ (95% CI) | Krippendorff's α | Spearman ρ | Within-1 准确率 / MAE | 严重误判率 (\|err\|>=2) |
|---|---:|---:|---:|---:|---:|
| **Baseline：裸 Prompt (`qwen-flash`)** | 0.4776 `[0.3310, 0.6091]` | 0.4955 | 0.5410 | — | 21.30% |
| **Stage-1：`deepseek-v4.1-flash` + Checklist Veto（未做尺度对齐）** | 0.4250 `[0.3003, 0.5394]` | 0.3442 | **0.6040** | — | — |
| **Stage-2：`deepseek-v4.1-flash` + Checklist + Dev 拟合样本外尺度校准 (`ScoreScaleCalibrator`)** | **0.6106** `[0.4706, 0.7198]` (**+0.1330, p=0.028**) | **0.5851** | **0.6049** | **89.81%** / **0.6019** | **10.19%** (**-52.2%**) |

> **关键实战发现（为何需要“两阶段校准”与 Shadow Mode）**：
> 在真实 `HelpSteer2` 样本上，给 `deepseek-v4.1-flash` 加上严格 Critical-Veto Checklist 后，排序相关性 **Spearman ρ 明显高于基线（0.541 → 0.604）**，但绝对均分比人类专家系统性偏严约 1.0 分（均分 `2.94` vs 人类 `3.89`），导致直接看 κ 反而从 `0.478` 降到 `0.425`；此时 **Shadow Mode 立刻检测到 `24.1%` 门禁翻转并输出 `REJECT` 拦截上线**。随后通过 **Stage-2 样本外尺度校准（`ScoreScaleCalibrator`）**在 40 条 Dev 上拟合正则化仿射映射，在 108 条独立 Test 上将 Quadratic κ 显著提升至 **0.6106**（配对 Bootstrap 检验 `p = 0.028`，95% CI `[+0.0108, +0.2719]`），严重误判率腰斩（`21.30% → 10.19%`）。

### 2. 真实模型置信度校准、偏差消除与三级级联降本实测

| 真实实验项目 | 数据集与模型 | 治理前（Before） | 治理后（After, OOS） | 核心结论 |
|---|---|---:|---:|---|
| **Platt Scaling 置信度校准** | `HelpSteer2` (`deepseek-v4.1-flash` 真实 `logprobs`, Dev40→Test108) | Raw ECE **0.6147** | Calibrated ECE **0.1164** | 真实大模型 `logprobs` 严重过度自信，Platt 校准样本外降低 ECE **81.06%** |
| **双序 Pairwise 位置偏差治理** | **`lmsys/mt_bench_human_judgments`**（100 对真实人类标注，`qwen-flash` → 升级 `deepseek-v4.1-flash`） | 位置翻转率 **21.0%**，人工一致率 **60.0%** | 位置翻转率 **5.0%**，人工一致率 **62.0%** | 双序评测 + 冲突升级强模型将位置不一致率从 **21% 压降至 5%** |
| **5-Fold 样本外长度偏差去偏** | 35 对等义不同长反事实集（`deepseek-v4.1-flash` + Rubric） | 原始斜率 **-1.120** / 1k 字 | 5-Fold 样本外斜率 **-0.021** / 1k 字 | 2026 模型对模板化注水呈现负向惩罚偏置，对称 OLS 残差去偏同样有效中和 |
| **三级级联降本（样本外 Test）** | `HelpSteer2` Test (`qwen-flash` → 校准 `deepseek-v4.1-flash` → HITL) | 全量 Tier-2 成本 100%，κ = 0.6106 | 成本下降 **58.51%**，级联 κ = **0.5702** | 流量拆分：Tier-1 `64.8%` / Tier-2 `31.5%` / HITL `3.7%` |
| **死信队列（DLQ）与并发缓存** | 150 条真实 `deepseek-v4.1-flash` 并发调用 | 2 条超时/异常请求 | 全部拦截入 DLQ（零静默兜底 `score=3`） | SQLite SHA-256 缓存二次回放命中率 **100%**、延迟 <1ms、成本 **\$0** |

---

## 三、离线确定性回归基准（CI 门禁零外部依赖复现）

除真实 API 实验外，仓库同时保留了 **400 条内置 Golden Set 离线确定性基准**（供无 API Key 环境下 CI 回归与单测验证，详尽结果见 [full_benchmark_report.json](benchmarks/results/full_benchmark_report.json)）：
- 人类二次 κ 上限 `0.9198`（Fleiss' κ `0.6942`），Judge κ 演进 `0.7021 (BLOCKED) → 0.8626 → 0.8803 (PASSED)`；
- 5-Fold 样本外长度斜率 `+1.5765 → -0.0566`；位置翻转率 `44.0% → 4.25%`；自我偏好 SPI `+0.0808 → +0.0166`；
- 样本外级联降本 `54.48%`；离线 + 在线无标注漂移监控均准确触发 `CRITICAL` 告警。

---

## 四、快速开始

### 1. 安装与全量测试（15 项单测 + 跨项目 `agentbench-lite` 集成测试）

```bash
cd judgelab
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
```

### 2. 复现真实 DashScope API + 公开基准实验

```bash
# 1. 下载真实公开人类标注集 (nvidia/HelpSteer2, lmsys/mt_bench_human_judgments, allenai/reward-bench)
.venv/bin/python scripts/download_public_benchmarks.py

# 2. 配置阿里云百炼 API Key 并一键运行真实实验（结果自动缓存至 .judgelab_data/live_cache.db）
export DASHSCOPE_API_KEY="sk-..."
.venv/bin/python benchmarks/run_live_benchmark.py
.venv/bin/python benchmarks/enrich_live_report.py
```

### 3. 常用 CLI 与 Web 控制台

```bash
# 离线 400 样本基准 & CI 回归门禁
.venv/bin/judgelab benchmark
.venv/bin/judgelab gate --judge strong-deepseek-r1 --limit 400

# 并发评测 / 偏差审计 / Platt 校准 / Shadow 灰度 / Bad Case 归因
.venv/bin/judgelab evaluate --judge live-dashscope-deepseek-v4-1-flash --dataset data/public/helpsteer2_val_150.jsonl --concurrency 8 --cache
.venv/bin/judgelab bias --judge calibrated-qwen3-8b --strategy escalate
.venv/bin/judgelab calibrate --judge calibrated-qwen3-8b --method platt_scaling
.venv/bin/judgelab shadow --prod calibrated-qwen3-8b --shadow strong-deepseek-r1
.venv/bin/judgelab bad-cases

# 启动交互式 Web 控制台 + Prometheus /metrics
.venv/bin/judgelab serve --port 8081
# 控制台: http://127.0.0.1:8081  |  Prometheus: http://127.0.0.1:8081/metrics
```

---

## 五、与项目 1 (`agentbench-lite`) 双向联动

已在 [agentbench-lite/src/agentbench/graders/llm_judge.py](../agentbench-lite/src/agentbench/graders/llm_judge.py) 原生支持通过 `AGENTBENCH_JUDGELAB_URL`（HTTP 委派）或进程内 `CalibratedLLMGrader` 将第 4 层 Grader 无缝切换至 JudgeLab 校准级联后端，并通过了跨项目端到端集成测试（`tests/test_production_hardening.py::test_cross_project_agentbench_lite_integration`）。
