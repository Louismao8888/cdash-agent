# CDash 分诊 Agent（Albany）

从 [my.cdash.org](https://my.cdash.org/index.php?project=Albany) 拉取 Albany 每天的 build 和 test，找出**新出现的失败**（PASSED → FAILED），给出新旧值、差值、机器、commit 对，再到 Albany / Trilinos / ali-perf-tests 三个仓库里查两次 run 之间的 commit、PR 和改动文件，最后由模型综合证据回答问题。模型来自 [OpenRouter](https://openrouter.ai) 或 Stanford AI API Gateway，由用户选择。

## 运行

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python agent.py --date 2026-10-07      # 启动时先问用哪个模型
```

- **Key 都放在项目根目录的 `.env`**（已 gitignore，不要提交）：

  ```
  GITHUB_TOKEN=github_pat_...
  OPENROUTER_API_KEY=sk-or-v1-...
  STANFORD_AI_API_KEY=...
  ```

  只填用得到的就行。环境变量里已有的同名变量优先于 `.env`。
- `GITHUB_TOKEN`：只需要读公开仓库的权限，API 限额从 60 次/小时提到 5000 次/小时。没有 token 也能用，PR 归属会退回本地匹配。
- **不调用任何模型的分诊报告**：`.venv/bin/python agent.py --triage --date 2026-10-07`（加 `--judge` 会用便宜的子调用模型给嫌疑 PR 打分）。
- 单次提问：`.venv/bin/python agent.py --date 2026-10-07 -q "10-07 新坏了哪些测试？是哪个改动导致的？"`（加 `--code` 等同于 `/code`）
- **GUI**：`.venv/bin/python gui.py --date 2026-10-07`，然后打开 http://127.0.0.1:8080（默认只监听本机；`--port`、`--offline` 等参数和 REPL 相同）。详见下面的 [GUI](#gui)。
- 离线：`--offline` 只用本地缓存，不访问 CDash / GitHub，也不会覆盖缓存。需要联网的 CDash 工具（`test_history`、`cdash_graphql`）在离线时直接报错，不会返回空结果。
- 测试：`.venv/bin/pip install -r requirements-dev.txt && .venv/bin/pytest -q tests`（离线，用 `tests/fixtures` 里裁剪过的真实数据；需要 git 仓库的测试在没有 `data/repos` 时自动跳过）。

### REPL 命令

带 * 的命令不调用模型，直接运行确定性代码，免费。

| 命令 | 作用 |
|---|---|
| `/new [DATE]` * | 当天新出现的失败，按事件（incident）分组 |
| `/code 问题` | 提问，但模型必须先用 `show_diff` 读代码改动才能回答：不读就追问一次并强制调用 `show_diff`；还不读，就在回答末尾标出警告。回答末尾列出实际读过的 diff |
| `/incidents [STATUS]` * | 已保存的事件（open / explained / needs-human / dismissed / all） |
| `/incident ID` * | 一个事件的全部细节 |
| `/investigate ID` * | 这个事件背后的 commit / PR / 文件证据（failure 的 `I…` 和性能的 `P…` 都可以） |
| `/perf [SINCE [UNTIL]]` * | 通过测试的性能回归：检测器事件 → 对齐 → 性能 incident（见[性能回归](#性能回归通过的测试变慢变快)） |
| `/resolve ID [结论]` * | 确认根因，标记为 explained（不写结论时用模型提议的结论）。模型自己只能标 `needs-human` |
| `/dismiss ID 原因` * | 标记为不需要处理 |
| `/remember 文本`、`/notes [词]` * | 存一条以后的会话也能看到的笔记 / 搜索笔记 |
| `/pending`、`/approve N`、`/reject N` * | 模型提出的写操作（需要人批准才执行；目前还没有写工具） |
| `/usage`、`/profile` * | 按角色统计的 token 和费用 / 当前用的模型 |
| `/model [ROLE] [REF]` * | 不带参数：显示每个角色用的模型。`/model stanford:claude-opus-5-5` 切换 orchestrator，`/model subcall stanford:claude-haiku-4-5` 切换其他角色。换成付费模型前会先问 y/N。对话保留 |
| `/costs [DAYS]` * | 各 API（provider）和模型的费用：问题数、调用数、token、费用、平均每个问题的费用。不带参数是全部历史，`/costs 7` 是最近 7 天。`/usage` 末尾也会列出本次会话的这张表 |
| `/models [live]` * | 推荐的模型列表；`live` 另外列出 Stanford key 实际能用的全部模型 |
| `/date D`、`/refresh` | 切换日期（对话保留）/ 重新抓取当天数据 |
| `/reset`、`/quota`、`/quit` | 清空对话 / 免费额度 / 退出 |

## GUI

`gui.py`（NiceGUI）和 REPL 用同一个 `Agent`，所有浏览器标签页共享一个对话。

- **选模型**：页面顶部的下拉框决定由哪个模型回答问题。🔒 表示缺少对应的 key；也可以直接输入任意 `provider:id`。选付费模型会先弹出确认框，取消就保持原来的模型。模型正在回答时不能切换。
- **费用**：顶部 💳 按钮打开“各 API 的费用”：本次会话、最近 24 小时、全部历史，按 provider 和模型列出（和 `/costs` 相同）。
- **左侧栏**（不调用模型）：当天新失败、按状态筛选的 incident 列表、待批准的操作。点开一个 incident 会显示每个测试的计算值/期望值/超出容差倍数、commit 对，并提供“调查代码”“问 agent 原因”“确认原因”“忽略”按钮。
- **提问**：模型工作时，每次工具调用都实时显示成一行（转圈 → ✓），点开能看到结构化的结果卡片：diff 按文件折叠并高亮，PR 卡片显示信号标签，incident 显示比较表。“读代码”开关等同于 `/code`。
- **回答**：模型用 `final_answer` 工具交回答案，GUI 把它显示成结论卡片（摘要、置信度、提议的原因、需要人来决定的事、证据链接、确认按钮），下面是 Markdown 正文。模型如果直接回文字，就只显示正文；正文里超过 8 行的代码块默认折叠，CDash / GitHub 链接显示成带图标的标签，Markdown 经过 sanitize。
- 不做 token 流式：回答一次性显示，等待时看到的是工具调用的进度。
- **语言**：界面默认英文，右上角的“中文 / EN”按钮切换，选择保存在 `.nicegui/`（已 gitignore）。界面字符串都在 `gui_i18n.py`。模型的回答不翻译，它用提问的语言回答。对话记录保存在服务端，所以切换语言或刷新页面都不会丢。

实现方式：`Agent.ask(on_event=...)` 发出 `events.py` 里的事件（`ToolStart`、`ToolResult`、`Notice`、`Answer`）。工具可以把给 GUI 的结构化数据放进 `state["display"]`（模型只看到文本），没有专门卡片的工具会显示成可折叠的原始文本，所以新加工具不需要先改 GUI。

## 性能回归（通过的测试变慢/变快）

除了 PASSED → FAILED，agent 也分析**仍然通过、但计时器水平发生变化**的性能测试。检测由组员的 PELT 检测器（`model/`，见 [model/README.md](model/README.md) 和 [model/MODEL_CARD.md](model/MODEL_CARD.md)）完成，agent 负责对齐、调查和下结论。

### 一次性安装检测器的环境

`model/` 有自己的依赖（numpy、pandas、scipy、ruptures），和 agent 的环境分开：

```bash
python3 -m venv model/.venv && model/.venv/bin/pip install -e ./model
```

### 运行检测器，生成 agent 的输入

```bash
.venv/bin/python perfdetect.py
```

一条命令依次运行：
1. `prepare-sandia-observations --mode latest`：从 sandialabs/ali-perf-data 下载 blake 最新的 `ctest-*.json`（每次用一个临时缓存，`model/` 自己的缓存保持固定版本），取计划里 9 条序列的通过的运行；
2. `flag-performance-changes`：用 `model/config/pelt.json`（l1、c=1、min_size=7）找变化点；
3. `perfevents.from_pelt`：每个边界转成一个 `candidate` 事件（需要证据，不是确认的回归）。

结果在 `data/perf/pelt-latest.jsonl`（不提交），`data/perf/pelt-latest.json` 记录 ali-perf-data 的版本、分析截止日期和数量。整个过程约 8 秒。

**agent 默认读这个文件**；还没运行过 `perfdetect.py` 时，退回到 `perf_events/label_master.jsonl`（组员标注的 CSV 转换来的模拟输入，101 个事件）。两者不会同时读，`perf_regressions` 的输出第一行写明用的是哪一个。`--perf-events PATH` 可以指定别的输入，`python perfevents.py check` 校验格式。

### 窗口规则（组员的 instruction）

每个 PELT 候选：
1. **默认窗口**：`previous_observation_date` → `estimated_change_date`，即边界两侧旧段最后一次和新段第一次运行，用这两次运行实际测试的 Albany / Trilinos commit，两个仓库分开调查（`investigate(id)`）。
2. **证据不足时，扩展窗口**（`investigate(id, window="expanded")`，GUI 卡片上的 **Expanded window** 按钮）：真实边界可能离 PELT 的边界最多 3 次运行（选参数时用的容差），所以范围是第 i−4 到第 i+3 个观测，不跨过相邻的检测边界。它覆盖的是边界估计的不确定性，**不是统计置信区间**。在 reference 数据上，PELT 命中的 36 个标注 shift 有 34 个落在默认窗口里，36 个全部落在扩展窗口里。
3. **扩展窗口里变化日期之后进来的 PR** 标为“仅作背景，不自动算原因”，排在最后。
4. **拿不到实际测试的 commit 时**，用变化日期前后 5 天的 git 历史，标为近似（APPROXIMATE）。MALI 的 case 不记录 commit，用当晚其他 case 的 commit，也标为近似。

报告里保留检测器给的 `direction` 和 `change_percent`，每个检测都写明是待证实的候选。

### 对齐、分组和调查（`perfregress.py`，不用模型）

- **对齐**：只用通过的运行（和检测器的序列一致，失败的那几晚单独列出）；本地 ali-perf-data 没有那么新的数据时先 fetch；timer 显示名换成 json 的键（机器的 `config.json` 加上 2022–2024 报告里的旧名字）；算前后中位数和实测变化（看是否证实检测器），列出这个 case 其他 timer 的变化。前后的基线不会越过同一序列相邻的另一次变化。
- **分组**：同一台机器、同方向、同一 commit 范围的事件合成一个性能 incident（id `P<yymmdd>-…`，kind `perf_slower` / `perf_faster` / `perf_transient`），和 failure incident 存在同一张表里，所以 `get_incident`、`investigate`、`final_answer`、`/resolve`、`/dismiss`、GUI 都能直接用。
- **调查**：复用 failure 的 PR 证据，排序依据换成 timer 对应的代码：fill 对应 Albany evaluators、Phalanx、Sacado、Kokkos；preconditioner 对应 MueLu、FROSch（shylu）、Ifpack2；solve 对应 Belos、NOX，再加上 suspect packages。“改了 Test Value”在这里不算信号。
- **模型**：`perf_regressions` → `get_incident(P…)` → `investigate(P…)`（必要时 `window="expanded"`）→ `perf_series`（每晚的数值和 commit）→ `show_diff` → `final_answer`。

```bash
.venv/bin/python agent.py --triage --perf 2026-09-01      # 不调用模型的性能报告（从这天起的候选）
```

GUI 左侧栏的 **Performance regressions** 按钮显示最新 25 个候选对应的 incident；性能 incident 的卡片显示检测器和实测的变化、两次运行和它们的 commit、timer 表，以及扩展窗口按钮。

## 模型分工与费用

**由用户决定用哪个模型（human in the loop）**：REPL 在没有给 `--profile` / `--model` 时，启动前列出模型让用户选（直接回车 = 免费模型）；之后随时可以用 `/model` 切换，GUI 用顶部下拉框。换成付费模型前一定先确认。模型自己没有换模型的工具。

模型写成 `provider:id`：
- `openrouter:anthropic/claude-sonnet-5.5`、`openrouter:nvidia/nemotron-3.5-super-vl:free`
- `stanford:claude-opus-5-5`、`stanford:gpt-5.5`（Stanford 的模型名不带厂商前缀）
- 不写 provider 时：带 `/` 或以 `:free` 结尾的算 OpenRouter，其余算 Stanford。

`--profile` 为每个角色选一组模型，`-q` 和 GUI 默认 `free`：

| 角色 | 用途 | free（默认） | stanford | paid | opus |
|---|---|---|---|---|---|
| orchestrator | 有记忆的会话：多轮对话 + 工具调用 | `nvidia/nemotron-3-ultra-550b-a55b:free`（备用 3.5-super-vl / lightning） | `claude-sonnet-5` | `anthropic/claude-sonnet-5.5` | `anthropic/claude-opus-5.5` |
| subcall | 无状态：一次 system + user，输出 JSON（给嫌疑 PR 打分） | `nvidia/nemotron-3.5-super-vl:free` | `claude-haiku-4-5` | `anthropic/claude-haiku-4.5` | 同左 |
| summarizer | 无状态：压缩旧对话 | 同 subcall | 同左 | 同左 | 同左 |
| （不用模型） | 检测、解析、分组、commit 范围、PR 归属、yaml 定位 | — | — | — | — |

**Stanford AI API Gateway**（`https://aiapi-prod.stanford.edu/v1`，兼容 OpenAI 格式）：
- Key 来自 AI API Gateway Request 的邮件，每个 key 只能用申请时选的模型（`/models live` 查看）。
- 响应里只有 token 数，没有费用。费用按 `llm.py` 里的 `STANFORD_PRICES` 估算，用于同一个预算上限，显示时标 "estimated"。表里没有的模型按 Opus 级的价格（$5/$25 每百万 token）算，宁可早停。
- 没有备用模型；推理强度默认不开（对 Claude 来说会打开 extended thinking，更贵），`--effort` 会以 `reasoning_effort` 发出去。Claude 模型同样加 `cache_control`，实测缓存生效。
- 在 Claude Code 的 sandbox 里，OpenAI SDK 连不上 OpenRouter 和 Stanford，要在 sandbox 外运行；自己的终端里没有这个问题。

- **费用记录**：每次调用都在 `data/agent.db` 的 `llm_usage` 里记下 provider、模型、token、费用、费用是否为估算，以及属于哪个问题，所以可以按 API 比较“每个问题花多少钱”。2026-11-25 之前的记录没有问题编号，表里显示 `-`。
- 付费模型（两个 provider 合计）有上限：每次会话 `--session-budget`（默认 $2），每个 UTC 日 `--daily-budget`（默认 $5），超过就停下并提示。每次调用都记在 `data/agent.db`。
- 对 `anthropic/` 和 `google/gemini` 模型，system prompt 和最新的用户消息会加 `cache_control`，多轮工具调用时前缀走缓存。
- `--model provider:id` / `--effort` 可以覆盖 orchestrator 的模型和推理强度（也可以设环境变量 `AGENT_MODEL` / `AGENT_PROFILE`）。
- 免费额度：每分钟 20 次请求；从未充值的账户每天 50 次（充值过 ≥$10 为 1000 次）。agent 每做一轮工具调用就算一次请求。
- 如果报 404 "data policy"，到 [openrouter.ai/settings/privacy](https://openrouter.ai/settings/privacy) 打开允许免费模型的数据选项。

## 记忆（在程序里实现，模型 API 本身没有状态）

1. **会话记忆**：每一步都把对话历史发给模型。超过预算（约 6 万 token）时，较早的工具结果换成短占位；还不够就让 summarizer 把最早的几轮压成摘要放进 system prompt，再从历史里删掉。
2. **持久记忆**（`data/agent.db`）：事件及其状态/结论、人的决定、笔记、上一次会话的摘要。每次会话开始时把摘要放进 system prompt，所以新会话知道之前查到了什么、决定了什么；同一个 commit 范围的调查结果会被缓存复用。
3. **笔记**：模型可以调用 `remember` / `recall`，用户可以用 `/remember` / `/notes`。

**旧证据与过期**：证据版本 = `failparse.PARSER_VERSION` + `investigate.INVESTIGATE_VERSION`（例如 `p2.i2`）。
- 会话内：派生证据类工具（`investigate`、`get_incident` 等）的结果会记下产生时的版本，版本变化时在历史里替换成 `[expired ...]`；同一个调用在后面的问题里再次执行时，旧结果替换成 `[superseded ...]`。
- 持久记忆：会话摘要和事件结论都记下版本，版本不一致时在 system prompt 里标为 STALE。会话摘要由 summarizer 模型写成，可能有错（曾经编造过测试 id），所以一律标注"未经核实，id 和数字要用工具重新核对"。

## 结构

| 文件 | 作用 |
|---|---|
| `cdash_client.py` | CDash GraphQL 客户端（只读）；`cdash_time` 修正 CDash 时间戳（见下） |
| `snapshot.py` | 抓取某个测试日的全部数据，缓存到 `data/Albany/<date>/`（schema v2） |
| `daydata.py` | 单日查询，给模型的紧凑文本；`build_triage` 一次给出一个 build 的摘要、与上一次运行的差别、configure 问题、编译错误和按原因分组的失败测试 |
| `failparse.py` | 确定性解析：回归比较行、response 值、banner / configure 里的 commit、失败分类 |
| `history.py` | 多日数据：每个 (site, build, test) 每天一个 Run；合并同一 build 里的重复提交；按优先级确定每个测试的 commit；每天的解析结果缓存在 `extracts.json` |
| `regress.py` | PASSED → FAILED 检测、上次通过的值、之后几天的稳定性、事件分组 |
| `repos.py` | 本地 partial clone（`data/repos/`）、commit → PR 归属、带缓存的 GitHub API |
| `perfdata.py` | 从 ali-perf-data 读性能测试的完整日志（CDash 上被截断的值），commit 对不上就不用 |
| `perfdetect.py` | 一条命令运行 `model/` 的下载器和 PELT，再转换成 agent 的输入 `data/perf/pelt-latest.jsonl` |
| `perfevents.py` | 检测器 → agent 的交接格式 `perf-event/1`（JSONL）：PELT 候选的转换（窗口规则）、`label_master.csv` 转换、默认输入、校验 |
| `perfseries.py` | ali-perf-data 每晚的 `ctest-*.json` 计时序列：机器、timer 名对应、commit，按需批量下载，数据不够新时 fetch |
| `perfregress.py` | 性能事件的对齐（只用通过的运行）、分组成 `P…` incident、按窗口规则调查（默认 / 扩展 / 前后 5 天）和渲染 |
| `model/` | 组员的检测器组件（标注 notebook、Sandia 数据下载、PELT、model selection），有自己的依赖 |
| `tools_perf.py` | 工具 `perf_regressions`、`perf_series`；旧版本对齐的 incident 读取时自动重新对齐 |
| `testdefs.py` | 找到定义测试的 yaml（ali-perf-tests 或 Albany）并解析 `Regression For Response`（逐行解析，为以后的 rebless 做准备） |
| `investigate.py` | 一个事件的证据包：每个仓库的 PR 单元、文件、信号和排序；可选的子调用打分 |
| `store.py` | SQLite 持久状态：事件、调查缓存、笔记、会话、决定、待批准操作、用量、HTTP 缓存 |
| `llm.py` | 按角色路由模型、预算上限、缓存、无状态 JSON 调用 |
| `events.py` | `Agent.ask` 发出的事件，以及 `final_answer` 的字段 |
| `gui.py`、`gui_render.py`、`gui_i18n.py` | NiceGUI 界面；各种卡片和 Markdown 兜底渲染；中英文界面字符串 |
| `memory.py` | 会话压缩、持久记忆摘要、会话结束时的总结 |
| `tools.py` / `tools_triage.py` | 单日工具 / 分诊工具（`@tool`，带权限等级 read / fetch / memory / write） |
| `agent.py` | 工具调用循环、写操作审批门、命令行和 REPL |

新增工具：在 `tools.py` 或 `tools_triage.py` 里写一个带类型标注和 docstring（含 `Args:`）的函数，加上 `@tool`（或 `@tool(level="fetch")`），放进返回列表即可。`level="write"` 的工具不会被模型直接执行，只会生成一条待批准的操作，需要人在 REPL 里 `/approve N`。

## 数据来源与关联方式

- **CDash**：每天的 build / test / 输出 / configure 日志。测试日 D = D-1 21:00 到 D 21:00（美东），与 CDash 网页 `date=D` 一致。
- **测试的 commit**：优先用测试自己的 Albany banner，其次同一次提交（同一 build 里 test id 连续的一批）的多数票，再其次 build 的 configure 日志（`ALBANY_GIT_COMMIT_ID`、`Trilinos_GIT_COMMIT_ID`）。Trilinos 用 develop 分支，Albany 用 master。
- **ali-perf-tests**：性能测试的 yaml。nightly 在开始跑之前 `git pull`，commit 不会被记录，所以用"run 开始时间之前 master 上最后一个 commit"推断。
- **ali-perf-data**：性能测试的完整 `LastTest_<stamp>.log.bz2`，文件名对应 CDash build 的 stamp；只有当日志里的 commit 与 CDash 一致时才使用。
- **PR 归属**：merge / squash 提交信息 → GitHub API `commits/{sha}/pulls`（有缓存）→ 离线时用（作者邮箱、作者时间、标题）匹配 `refs/pull/*/head`（能找到像 Albany #1222 这样 rebase 合入的 PR）。

## 已知的数据问题（已处理）

- CDash GraphQL 返回的时间其实是 UTC，却标成了 `-04:00`（已用 index API 的 epoch 和 CTest 自己的 "Start testing: 03:01 MDT" 核对）。`cdash_time()` 会去掉这个错误的偏移；按天归属在本地用修正后的时间判断。
- CTest 把**通过**的测试输出截到 1024 字节：Albany 自己的测试大多仍保留 response 值；性能测试没有，要从 ali-perf-data 取。
- GraphQL 的 `buildErrors` 按提交顺序混着返回 error 和 warning：frontier 的 MALI build 前 20 条全是 CMake 警告，真正的编译错误一条都没取到。现在快照分开取（`build_error_samples` 只放 error，`build_warning_samples` 放前 5 条 warning）。旧快照没有重抓：缓存里的 error 少于 build 报告的数量时，`build_triage` 会到 CDash 补取，离线时会说明缺了几条。
- 数据不完整时明确说出来：快照在当天结果定下来之前抓的，或者一个 build 都没有（例如 10-18 是在 10-17 抓的），工具结果开头会加 `Data warning`；`new_failures` 遇到没有数据的日期会报错，不再显示"No new failures"；测试输出没缓存时会注明，不会当成空输出。
- 同一个 build 里可能有同一个测试的多次提交（例如 pm-gpu 先 NOT_RUN 后 FAILED）：取 id 最大且不是 NOT_RUN 的那一次。
- `corePDEs_SteadyHeat2D_RegressFail` 是故意失败的测试（PASSED，但输出里有 `!=`），只有 FAILED 的测试才会被当成数值失败。
- 比较的判定与 Albany 源码一致（`RegressionTests::scaledCompare`）：只有 |差| 同时超过 abs tol 和 rel tol ×（两数绝对值的平均）时才算失败；报告里同时给出两个超出倍数。

## 限制

- agent 不能重新编译或运行测试，给出的是带证据的嫌疑排序和解释，最终由人确认（必要时 `git bisect`）。
- 更新参考值（rebless）和开 PR 的工具还没有实现；审批门和测试定义定位已经就绪。
- 机器环境的变化（module、驱动、MPI）不在 git 里，只能通过"commit 没变"、configure / 编译器信息间接判断。


## Labeling and selected PELT model

The standalone [model component](model/README.md) contains the representative-series
selection plan, human labeling notebook, final reference labels, and selected offline
PELT detector. See [model/MODEL_CARD.md](model/MODEL_CARD.md) for the selected
parameters, evaluation results, and limitations.

Install from the repository root with `python -m pip install -e './model[labeling]'`.
Open `model/notebooks/Labeling.ipynb` for labeling, or use
`flag-performance-changes --input observations.csv --config model/config/pelt.json --output events.jsonl`
to flag changes in normalized observations. The labeling notebook automatically downloads and prepares public Sandia data when
its input is missing; see model/README.md for the standalone download command. The detector currently emits its own candidate schema; it is not yet
connected to the agent's `perf-event/1` input or investigation flow.
