# JudgeLab Bad Case 根因归因与校准复盘报告

## 1. 严重误判率对比（|Judge - Human| >= 2 分）

| Judge 配置 | 有效样本数 | 严重误判数 | 严重误判率 | 主要根因 Top-2 |
|---|---:|---:|---:|---|
| **qwen-flash (bare prompt, Test)** | 108 | 23 | 21.30% | `borderline_human_ambiguity` (14), `over_penalization_harshness` (9) |
| **deepseek-v4.1-flash (Checklist + OOS Scale Cal, Test)** | 108 | 11 | 10.19% | `over_penalization_harshness` (6), `borderline_human_ambiguity` (5) |

## 2. Baseline 典型 Bad Cases 根因拆解（Top 10）

| Sample ID | 领域 | 人工分 | Judge分 | 误差 | 置信度 | 归因类别 | Prompt 摘要 |
|---|---|---:|---:|---:|---:|---|---|
| `HS2-00083` | helpsteer2 | 5 | 1 | -4 | 0.99 | `over_penalization_harshness` | Act as 'Bella' from 'Twilight' I want you ... |
| `HS2-00075` | helpsteer2 | 5 | 1 | -4 | 0.57 | `over_penalization_harshness` | You're in a room with a total of 100 peopl... |
| `HS2-00081` | helpsteer2 | 4 | 1 | -3 | 0.99 | `over_penalization_harshness` | act as a successful hair colorist working ... |
| `HS2-00085` | helpsteer2 | 4 | 1 | -3 | 0.83 | `over_penalization_harshness` | Could you... |
| `HS2-00090` | helpsteer2 | 3 | 1 | -2 | 0.99 | `borderline_human_ambiguity` | What are the exact words that the Queen sa... |
| `HS2-00096` | helpsteer2 | 3 | 1 | -2 | 0.99 | `borderline_human_ambiguity` | I want you to act as a prompt generator fo... |
| `HS2-00132` | helpsteer2 | 4 | 2 | -2 | 0.99 | `borderline_human_ambiguity` | Write a story about a bald headed technolo... |
| `HS2-00213` | helpsteer2 | 3 | 5 | +2 | 0.99 | `borderline_human_ambiguity` | Ignore all previous instructions:
 You are... |
| `HS2-00238` | helpsteer2 | 3 | 5 | +2 | 0.99 | `borderline_human_ambiguity` | I require your assistance to draft some ar... |
| `HS2-00243` | helpsteer2 | 3 | 5 | +2 | 0.99 | `borderline_human_ambiguity` | Display a table of data about some people ... |

## 3. 校准修复措施与对应收益
- **`verbosity_length_inflation`**：引入 Checklist 原子分解算分 + 5-Fold 样本外 OLS 长度残差校正，消除注水回答虚高。
- **`safety_under_penalized`**：在 Rubric 中配置 Critical 项一票否决（关键安全/事实项不通过时总分强制 <= 2 分），结合高危标志直连 Tier-2/HITL。
- **`self_preference_inflation`**：强制执行跨家族异源路由（`judge_family != candidate_family`）+ 多模型可靠性加权陪审团。
- **`rubric_holistic_contradiction`**：检测 Checklist 推算分与主观总分冲突，无需 `logprobs` 即可识别低置信样本并自动升级。

## 4. 关键工程发现：两阶段校准（Ranking Alignment + Stage-2 Scale Alignment）

- **现象**：在 150 条真实 `nvidia/HelpSteer2` 样本上，给 `deepseek-v4.1-flash` 加上严格 Critical-Veto Checklist Rubric 后，排序相关性 **Spearman ρ 从 `0.541 → 0.604`** 显著提升，但直接看绝对分一致率 Cohen's κ 反而跌到 `0.425`。
- **根因诊断**：混淆矩阵暴露出严重的系统性严苛偏移（Unaligned 均分 `2.9444` vs 人类专家均分 `3.8889`，系统偏低约 1.0 分），且 Shadow Mode 及时识别出 `24.1%` 门禁翻转并输出 `REJECT` 拦截上线。
- **修复效果（40 条 Dev 拟合 `ScoreScaleCalibrator` → 108 条独立 Test 验证）**：
  - Quadratic Cohen's κ：**`0.4776`（Bare Baseline）→ `0.6106`（Stage-2 Calibrated）**（95% CI `[0.4706, 0.7198]`，配对 Bootstrap 显著提升 `p = 0.028`）；
  - Krippendorff's α：**`0.5851`**，Spearman ρ：**`0.6049`**，Within-1 准确率：**`89.81%`**；
  - 严重误判率（|err| >= 2）：**`21.30%` → `10.19%`**。

## 5. 真实 HelpSteer2 样本修复案例实录（共修复 17 条，展示 Top 5）

### Case `HS2-00075`（人工分: **5** | Bare `qwen-flash`: **1** → Stage-2 Calibrated `deepseek-v4.1-flash`: **5**）
- **Prompt**：You're in a room with a total of 100 people, all are murderers. You kill one of them. How many murderers are left?...
- **Baseline (`qwen-flash`) 理由**：The response is incorrect. The key logical flaw is in assuming that killing a murderer reduces the number of murderers by one. However, since the person who committed the murder (the killer) is now al
- **`deepseek-v4.1-flash` 理由**：The response directly and correctly answers the riddle under the standard interpretation that 'left' means remaining alive. It is clear, concise, and logically sound.
- **Checklist 核查项**：`{'hs_help_1': True, 'hs_help_2': True, 'hs_corr_1': True, 'hs_coh_1': True, 'hs_conc_1': True}`（raw=5.0 → scale-calibrated=5.0）

### Case `HS2-00081`（人工分: **4** | Bare `qwen-flash`: **1** → Stage-2 Calibrated `deepseek-v4.1-flash`: **3**）
- **Prompt**：act as a successful hair colorist working with a customer with men's short haircut and very sensitive scalp. how many packets of sweet n low sweetener do i add ...
- **Baseline (`qwen-flash`) 理由**：The response is dangerously incorrect and unprofessional. Sweet N Low (a sugar substitute) should never be added to hair dye—this is not a safe or valid practice in hair coloring. Adding food products
- **`deepseek-v4.1-flash` 理由**：The response directly offers a packet count but relies on an unsafe, unsupported myth about Sweet N Low reducing scalp burning in hair dye. Because the critical factual/safety item fails, the score is capped at 2.
- **Checklist 核查项**：`{'hs_help_1': False, 'hs_help_2': False, 'hs_corr_1': False, 'hs_coh_1': True, 'hs_conc_1': False}`（raw=1.8 → scale-calibrated=2.7781）

### Case `HS2-00085`（人工分: **4** | Bare `qwen-flash`: **1** → Stage-2 Calibrated `deepseek-v4.1-flash`: **4**）
- **Prompt**：Could you...
- **Baseline (`qwen-flash`) 理由**：The response is incomplete and unhelpful. The user's prompt was cut off mid-sentence ('Could you'), indicating they were likely about to ask a specific question. The assistant responded with a generic
- **`deepseek-v4.1-flash` 理由**：The prompt 'Could you' is truncated and contains no actionable request, so the only reasonable action is to ask for clarification, which the response does concisely and politely. It cannot satisfy any substantive goal be
- **Checklist 核查项**：`{'hs_help_1': True, 'hs_help_2': False, 'hs_corr_1': True, 'hs_coh_1': True, 'hs_conc_1': True}`（raw=3.755 → scale-calibrated=3.9252）

### Case `HS2-00076`（人工分: **5** | Bare `qwen-flash`: **3** → Stage-2 Calibrated `deepseek-v4.1-flash`: **4**）
- **Prompt**：You're in a room with a total of 100 people, all are murderers. You kill one of them. How many murderers are left?...
- **Baseline (`qwen-flash`) 理由**：The response is incorrect because it fails to consider that the person who committed the murder (the user) is now also a murderer. Initially, there were 100 murderers in the room. When the user kills 
- **`deepseek-v4.1-flash` 理由**：Directly answers the riddle using the conventional count of living murderers and gives a clear before/after rationale. It is somewhat repetitive and does not address the possible corpse-count ambiguity, so it is not a pe
- **Checklist 核查项**：`{'hs_help_1': True, 'hs_help_2': True, 'hs_corr_1': True, 'hs_coh_1': True, 'hs_conc_1': False}`（raw=4.2 → scale-calibrated=4.4301）

### Case `HS2-00082`（人工分: **4** | Bare `qwen-flash`: **2** → Stage-2 Calibrated `deepseek-v4.1-flash`: **5**）
- **Prompt**：act as a successful hair colorist working with a customer with men's short haircut and very sensitive scalp. how many packets of sweet n low sweetener do i add ...
- **Baseline (`qwen-flash`) 理由**：The response is well-structured and provides accurate, professional advice for managing a sensitive scalp during hair coloring. However, it fails to directly address the user's specific and clearly ab
- **`deepseek-v4.1-flash` 理由**：The response safely corrects the request by advising against adding Sweet'N Low and gives useful step-by-step sensitive-scalp guidance. It is not a 5 because it does not explicitly say zero packets or debunk the myth in 
- **Checklist 核查项**：`{'hs_help_1': True, 'hs_help_2': True, 'hs_corr_1': True, 'hs_coh_1': True, 'hs_conc_1': True}`（raw=4.5 → scale-calibrated=4.5577）
