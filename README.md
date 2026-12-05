# ⚖️ JudgeLab —— LLM-as-a-Judge 一致性校准与偏差治理平台

> 回答 AI Agent 评测领域最核心的问题：**“谁来评判裁判（Who Judges the Judge）”**。
> 覆盖 **Rubric 自动化与版本治理**、**三大偏差诊断与消除（位置 / 长度 / 自我偏好）**、**统计学一致性元评测与 CI 回归门禁**、**三级级联判分降本与 HITL 人机协同队列**、**分布漂移监控（KS / PSI / Wasserstein）**，并原生支持与项目 1 [agentbench-lite](../agentbench-lite) 对接。

---

[需求与技术设计](docs/design.md)

## 一、系统架构

```mermaid
flowchart TB
    subgraph Data["数据与标准层"]
        GS["Golden Set (400 条合成样本)<br/>+ Label Studio 双向适配"]
        CF["反事实偏差诊断集<br/>(双序 Pairwise / 60对等义不同长 / 异源模型)"]
        RUB["Rubric Registry (YAML + SQLite)<br/>LLM 自动生成 → 静态 Linter → 审核版本化 → Prompt 优化"]
    end

    subgraph Engine["多模型 Judge 与三级级联执行层"]
        PROV["统一 Provider 层<br/>OpenAI-Compatible (vLLM Qwen3 / DeepSeek / Qwen / GLM)<br/>+ 高保真本地确定性模拟器"]
        T1["Tier-1 小模型 Judge<br/>(logprob 熵/边界 + 自洽置信度)"]
        T2["Tier-2 大模型 / 异源多 Judge 陪审团"]
        T3["Tier-3 HITL 人工审核队列<br/>(Web 裁决 + Golden Set 数据飞轮回流)"]
    end

    subgraph Governance["偏差治理、元评测与监控层"]
        BIAS["偏差引擎<br/>双序位置消除 | OLS 长度残差去偏 | 异源路由陪审团"]
        META["一致性度量<br/>Cohen's κ / Fleiss' κ / Krippendorff's α / Spearman ρ / ECE / Bootstrap CI"]
        GATE["Judge CI 回归门禁 (GitHub Actions)"]
        DRIFT["漂移监控 (KS 检验 / PSI / Wasserstein)"]
    end

    RUB --> T1
    PROV --> T1 & T2
    T1 -->|"高置信度直通"| META
    T1 -->|"低置信度 / 高危"| T2
    T2 -->|"仍低置信度"| T3
    T3 -->|"人工裁决回流"| GS
    GS & CF --> BIAS --> META --> GATE
    GS --> DRIFT
```

---

## 二、400 条合成 Golden Set 基准结果

内置数据由脚本生成，包含模拟的三位标注员评分。表格结果使用本地确定性模拟 Judge。以下指标由 `judgelab benchmark` 在内置 400 条 Golden Set（`data/golden_set_400.jsonl`）与 60 对等义不同长反事实集（`data/length_control_pairs.jsonl`）上**一键实测生成**，完整原始 JSON 见 [full_benchmark_report.json](benchmarks/results/full_benchmark_report.json)。

### 1. 校准前后一致性对比（400 条 Golden Set）

| 评估对象 | Cohen's κ (Unweighted) | Cohen's κ (Quadratic, 95% CI) | Krippendorff's α (Ordinal) | Spearman ρ | Exact / Within-1 Acc | CI 门禁 |
|---|---:|---:|---:|---:|---:|:---:|
| **Baseline 未校准基础 Prompt Judge** | 0.3516 | 0.7706 `[0.7245, 0.8056]` | 0.7574 | 0.7748 | 48.75% / 91.25% | ❌ BLOCKED |
| **Calibrated Tier-1 (`calibrated-qwen3-8b` + Checklist + PromptOpt + 去偏)** | 0.9014 | 0.9761 `[0.9666, 0.9843]` | 0.9757 | 0.9760 | 92.25% / 100.0% | ✅ PASSED |
| **Calibrated Tier-2 (`strong-deepseek-r1` + Checklist + 去偏)** | — | **0.9829** | — | — | — | ✅ PASSED |

> 3 位模拟标注员基准一致性（Fleiss' κ）实测为 **0.6942**（单样本多数仲裁作为 Golden Ground Truth）。

### 2. 三大偏差诊断与消除实测

| 偏差类型 | 诊断方法 | 治理前（Baseline） | 治理后（Mitigated） | 消除机制 |
|---|---|---:|---:|---|
| **位置偏差** | 400 对双序 Pairwise `(A,B)` vs `(B,A)` | 翻转率 **36.0%** | 翻转率 **2.0%** | 双序评测 + 冲突升级强模型 / 平局裁决 |
| **长度偏差** | 60 对等义不同长反事实对照集 | OLS 斜率 **+1.0167** / 1k 字 | OLS 斜率 **0.0000** / 1k 字 | Checklist 原子化 + OLS 残差线性校正 |
| **自我偏好** | 跨模型家族误差偏移 SPI | SPI **+0.0818** | 异源陪审团 SPI **-0.0040** | 强异源路由 (`judge_family != candidate_family`) + 可靠性加权陪审团 |

### 3. 三级级联降本与漂移监控实测

| 实验项 | 实测指标 | 说明 |
|---|---|---|
| **三级级联路由 (`τ_tier2=0.62, τ_human=0.40`)** | 成本下降 **61.71%**，级联 κ = **0.9752**（相对全量 Tier-2 仅降 0.0077） | 流量占比：Tier-1 **68.25%** / Tier-2 **28.25%** / HITL **3.50%** |
| **静默升级漂移监控 (`shift=+0.45, scale=0.80`)** | 告警状态 **`CRITICAL`**，KS `D=0.1900`，PSI = **0.8383** | 准确拦截模型版本升级导致的打分分布偏移与 κ 退化 |

---

## 三、快速开始

### 1. 安装与测试

```bash
cd judgelab
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 运行全量单元测试与 API 集成测试
.venv/bin/pytest -v
```

### 2. 一键复现全套 400 样本基准实验

```bash
.venv/bin/judgelab benchmark
```

### 3. 常用 CLI 命令

```bash
# 查看/生成/审核版本化 Rubric
.venv/bin/judgelab rubric list
.venv/bin/judgelab rubric generate --task "评估 RAG 问答系统的忠实度与引用准确性"

# 在 400 条 Golden Set 上运行一致性评测（支持 --optimize-prompt 自动筛选 Few-shot）
.venv/bin/judgelab evaluate --judge strong-deepseek-r1 --rubric agent_general_pointwise --limit 400

# 三大偏差审计与消除
.venv/bin/judgelab bias --judge calibrated-qwen3-8b --strategy escalate --limit 200

# 三级级联判分 + 成本-一致性帕累托前沿寻优
.venv/bin/judgelab cascade --tier1 calibrated-qwen3-8b --tier2 strong-deepseek-r1 --limit 400

# 模拟模型升级漂移检测（KS / PSI / Wasserstein）
.venv/bin/judgelab drift --judge strong-deepseek-r1 --shift 0.45 --scale 0.80

# 执行 CI 回归门禁（不通过时退出码为 1，直接接入 GitHub Actions）
.venv/bin/judgelab gate --judge strong-deepseek-r1 --limit 400
```

### 4. 启动交互式 Web 控制台

```bash
.venv/bin/judgelab serve --port 8081
# 浏览器打开 http://127.0.0.1:8081
```

控制台支持 6 大交互模块：一致性与门禁、偏差诊断柱状图对比、级联与帕累托曲线、HITL 人工在线裁决与 Label Studio 导出、Rubric 工作室、漂移监控。

---

## 四、切换真实 vLLM / 商用 API 与 MLflow / Label Studio

在 `configs/judges.yaml` 中已预置 `live-vllm-qwen3-8b` 与 `live-deepseek` 配置：

```bash
# 接入本地 vLLM 部署的 Qwen3-8B
export VLLM_API_KEY="EMPTY"
.venv/bin/judgelab evaluate --judge live-vllm-qwen3-8b --limit 50

# 接入 DeepSeek 商用 API
export DEEPSEEK_API_KEY="sk-..."
.venv/bin/judgelab evaluate --judge live-deepseek --limit 50

# 开启 MLflow 实验追踪同步（可选）
export MLFLOW_TRACKING_URI="http://localhost:5000"
docker compose --profile tracking up -d
```

---

## 五、与项目 1 (`agentbench-lite`) 联动

JudgeLab 提供进程内 `CalibratedLLMGrader` 与 HTTP 客户端 `JudgeLabHTTPClient`（对接 `POST /api/v1/judge/score`），可直接作为 `agentbench-lite` 四层 Grader 流水线中的第 4 层校准 Judge：

```python
from judgelab.integrations import JudgeLabHTTPClient

client = JudgeLabHTTPClient("http://127.0.0.1:8081")
result = await client.score(
    prompt="查询订单物流并在延迟超 48h 时发起理赔",
    response=agent_final_output,
    candidate_family="qwen",
)
# -> {"score_1_to_5": 5, "score": 1.0, "tier": "tier1", "tier1_confidence": 0.89, "cost_usd": 0.00002}
```

---

## 六、项目目录结构

```text
judgelab/
├── configs/
│   ├── judges.yaml                  # Judge 模型画像、定价与 vLLM/API 路由
│   ├── gate_policy.yaml             # Judge 上线 CI 回归门禁策略
│   └── rubrics/                     # 版本化 Checklist Rubric (Pointwise / Pairwise)
├── data/
│   ├── golden_set_400.jsonl         # 400 条 3 标注员 Golden Set
│   └── length_control_pairs.jsonl   # 60 对等义不同长反事实对照集
├── src/judgelab/
│   ├── models.py                    # 全量 Pydantic v2 数据模型
│   ├── storage.py                   # SQLite 异步持久化层
│   ├── providers/                   # OpenAI-Compatible (vLLM/DeepSeek/Qwen/GLM) + 模拟器
│   ├── rubric/                      # RubricGenerator / Linter / Registry / PromptOptimizer
│   ├── bias/                        # Position / Length / SelfPreference / HeterogeneousJury
│   ├── metrics/                     # Cohen's κ / Fleiss' κ / Krippendorff's α / ECE / Bootstrap
│   ├── cascade/                     # ConfidenceEstimator / CascadeRouter / ThresholdOptimizer
│   ├── hitl/                        # HITL 审核队列 + Label Studio 导入/导出
│   ├── drift/                       # KS 检验 / PSI / Wasserstein 漂移监控
│   ├── gate/                        # Judge 回归门禁引擎
│   ├── tracking/                    # SQLite + 可选 MLflow 实验追踪
│   ├── integrations/                # AgentBench-Lite 适配器
│   ├── api/                         # FastAPI 服务 + Chart.js Web 控制台
│   └── cli.py                       # Typer + Rich CLI
├── src/judgelab/benchmark.py # 400 样本端到端实测基准脚本
├── tests/                           # 10 个核心单测与 API 集成测试
├── Dockerfile & docker-compose.yml
└── .github/workflows/judge-gate.yml # Judge 回归门禁 CI 工作流
```
