# CDash Agent 测试报告（2026-10-17）

## 复测：修复分支 `fix/qa-2026-10-17` @ `db6728a`

测试和第一轮完全一样：单元测试、6 个日期的 triage、同一个 REPL 脚本、同样 12 个并行场景，每个问题限时 180 秒。和 REPL 一起，最多 5 个进程同时跑。代码是从 `git archive db6728a` 导出的副本，用的是同一个 `data/`。

### 已修好（验证过）

| 原问题 | 复测结果 |
|---|---|
| P0 本地仓库不更新 | 4 个 clone 都有了 branch refspec 并已更新（Albany `389cc068e`，ali-perf-tests `a5caae1`，ali-perf-data 有 15 个 frontier 日志）。10-14 能找到 Albany range；10-16 显示 "unchanged"；10-13 能看到 `a5caae1`，并且正确判断它不涉及失败测试的输入；frontier 的 last passing value 从 unknown 变成了 `-2.172359182340` |
| P1-b 空响应 | ultra 这次每轮都返回空响应，每次都自动切到 super，没有再丢失回答 |
| P1-c `/code` 答非所问 | "blake 上有多少个 build"：59 秒答出 10 个，并注明不涉及代码改动 |
| P1-d test_history | 用短 build 名也能映射到完整名（单元测试通过）。live 场景这次被 429 打断，没能看到完整回答 |
| P2-c 追问判断 | 读整段 range 的 diff 后不再多追问一轮 |
| 单元测试 | 53 个全部通过 |

### 并行场景

| 场景 | 第一轮 | 复测 |
|---|---|---|
| code：blake humboldt | 79.6s ✅ | **超时**（单独重跑：77.8s ✅，答案正确） |
| code：frontier inputs | 80.7s ✅ | 71.0s ✅，正确 |
| code：10-14 build_broken | 超时 | **超时**；单独重跑时**挂住超过 10 分钟**（见 R1）；REPL 里 157 秒给出答案 |
| code：10-14 gpu_fault | 超时 | 148.5s ✅，但结论过度（见 R4） |
| code：非代码问题 | 超时 / 答非所问 | 59.4s ✅，正确 |
| 普通：慢测试 | 97.5s | 45.2s ✅ |
| 普通：test_history | 89.6s，内容错误 | 30.4s，**被 429 限流打断**（见 R3） |
| 普通：记忆 | 81.1s | 76.1s ✅ |
| offline | 84.0s | 98.3s ✅（P2-a 还没修，468fb4 仍被归为"输入/环境"） |
| today | 18.2s | 157.3s ✅（明显变慢，原因是限流和重试） |
| triage --judge | 34.2s | 6.7s ✅ |
| triage offline | 2.2s | 1.2s ✅ |
| REPL 全流程 | 10.5 分钟，1 次丢失 | 271.5s，没有丢失 |

### 复测发现的新问题

- **R1（P1，导致挂住）：60 秒的 timeout 实际上不起作用。** `OpenAI(timeout=60)` 在 httpx 里是"两次收到数据之间的最长间隔"。OpenRouter 在模型排队或处理时，每 3 秒发一段空白（`\n         \n`），已用一次原始请求验证。所以只要模型不返回，请求就会一直挂着。抓到的一次：进程在 `_ssl__SSLSocket_read` 上挂了 10 分钟以上，CPU 0%，连接对端是 openrouter.ai。问题级的 150 秒 deadline 只在每轮开始前检查，同样拦不住。REPL 里最后一轮请求单独就用了 93 秒。
  - **修复**：给单次请求加上总时间上限，比如 `stream=True` 边收边计时、超时就关闭连接，或者放进线程里用 `future.result(timeout=…)` 并 `client.close()`。剩余时间按问题的 deadline 来算。
- **R2（P2）：ultra 现在每次都返回空响应**（0.5 秒，184 字节），每轮都要白发一次请求，请求数翻倍。建议连续空响应 2 次后，本会话内直接改用 fallback 模型。
- **R3（P2）：429 限流时整个问题直接失败。** 5 个进程同时跑时触发了 free-models-per-min（20 次/分钟）。R2 让请求数翻倍，加重了这个问题。建议遇到 429 时按 `X-RateLimit-Reset` 等待后重试一次，或者换 fallback 模型。
- **R4（P2，内容问题）：gpu_fault 结论过度。** 模型说两个 GPU memory access fault "almost certainly caused by" Trilinos ROL 快照里的改动。但同一事件的 later runs 是 10-15 PASSED（两个测试都是），10-16 一个 PASSED 一个 FAILED，更像是间歇性故障，不像确定性的代码改动。backend 的问题在于：非数值失败没有 "Stability" 推断，只有数值失败会比较后续几天的计算值。建议对非数值失败也给出一条结论，例如"后续用同样或更新的代码又通过了，说明是间歇性的"。code 模式的 prompt 也应该提醒：间歇性故障不要硬归因到 diff 上。
- **R5（P3）：** 10-14 build_broken 的回答说 Trilinos PR #15804 "极大概率"是原因，但模型并没有读 STK 的 diff，code 模式的警告也正确显示了。措辞过强。

### 还没修的（第一轮的 P2/P3）

P2-a（code changed 列没考虑 ali-perf-tests）、P2-b（code 模式不要求先 investigate）、P2-d（抓取今天和未来日期）、P3（judge 的 relevance 字段不是枚举、cdash_graphql 查询示例）。会话结束时生成摘要也还没有超时。

### 复测对环境的影响

- `data/repos/` 下 4 个 clone 被修复分支迁移：加了 fetch refspec，并且已经 fetch 到最新。这是修复本身要做的，旧代码也能正常使用。
- `data/agent.db` 再次恢复成复测前的备份，integrity_check 结果为 ok。

---

## 第一轮：`upgrade/regress-github` @ `ac78c16`

模型只用了 free profile（Nemotron :free），花费 $0。

## 结论

**Backend 现在还不能算没问题。** 单元测试、确定性命令、REPL、审批门、记忆和 code 模式的主流程都正常；对 10-07 的两个事件，code 模式给出的根因是对的，而且有代码依据。但有 1 个严重问题和 4 个高优先级问题：

- **P0**：4 个本地 git 仓库从克隆以后就没更新过。10-09 以后的事件，调查结果是错的或者是空的。
- **P1**：没有超时控制。12 个并行场景里有 3 个超过了 180 秒的时限。
- **P1**：模型返回空响应时不重试，前面跑了 11 轮的工作全部丢失。
- **P1**：问题和代码无关时，`/code` 会被强制读 diff 带偏，最后根本不回答问题。
- **P1**：`test_history` 永远查不到数据，模型随后编造了一份历史。

## 测了什么

| 类别 | 内容 | 结果 |
|---|---|---|
| 单元测试 | `pytest tests`，40 个 | 全部通过（17.8 秒） |
| 确定性命令 | `--triage`：10-07（离线 / 在线）、10-12、10-13、10-14、10-16；`--triage --judge` | 都能跑完；内容问题见 P0、P2 |
| REPL 会话 | `/profile /incidents /incident /code` 追问 `/pending /approve 999 /reject abc /dismiss 不存在的ID /remember /notes /date /usage /foo /quit` | 命令和错误处理都正常；会话摘要写进了 `sessions` 表；`/code` 有一次因为空响应失败（P1-b） |
| 并行（4 个进程同时跑，12 个场景，每个问题限时 180 秒） | 见下表 | 9 个通过，3 个超时 |
| code 模式边界情况（fake LLM） | 强制调用 show_diff 时 commit 不存在、整段 range 的 diff、中文回答 | 发现 P2-c |
| 并发 | 4 个进程同时写 `agent.db`、同时 `git fetch` | 没有出现 database locked 或 git 锁错误 |

### 并行场景（限时：问题 180 秒，triage --judge 240 秒，离线 triage 60 秒）

| 场景 | 用时 | 结果 | 内容是否正确 |
|---|---|---|---|
| code：blake humboldt 10-07 | 79.6s | ✅ | 正确：PR #1222，读了 `LandIce_EnthalpyResid_Def.hpp` 的 diff |
| code：frontier cop_fro_tch 10-07（Albany/Trilinos 都没变） | 80.7s | ✅ | 正确：ali-perf-tests `e1d1b57` 删掉了 `Needs Dissipation/Basal Friction`，读了 yaml diff |
| code：10-14 build_broken | 180s | ❌ 超时 | 本地 clone 过时，找不到 Albany commit，模型反复绕路（P0） |
| code：10-14 gpu_fault | 180s | ❌ 超时 | 同上，另有 2 次无效的 `cdash_graphql` 查询 |
| code：非代码问题"blake 上有多少个 build" | 180s | ❌ 超时 | 重跑一次，155 秒后才回答，而且答非所问（P1-c）；普通模式 21 秒答出"10 个" |
| 普通：10-14 相比 10-13 变慢的测试 | 97.5s | ✅ | 合理 |
| 普通：test_history | 89.6s | ✅ 但内容错 | 说"10 天都是 NOT_RUN"，实际是 10-01~06 PASSED、07~09 FAILED（P1-d） |
| 普通：跨会话记忆 | 81.1s | ✅ | 调用了 recall，读到了上一次会话的摘要 |
| `--offline` 提问 | 84.0s | ✅ 但有误判 | 把 I261007-468fb4 判成环境问题（P2-a） |
| `--date today` | 18.2s | ✅ | 合理 |
| `--triage --judge` | 34.2s | ✅ | 打分出来了，但 relevance 字段不是枚举值（P3） |
| `--triage --offline 10-16` | 2.2s | ✅ | 只差 P0 里提到的那条小问题 |

普通问题一般要 80–100 秒，最慢的一次光第一个模型请求就用了 60 秒，主要是免费模型本身慢。用户每次问完退出前，会话摘要还要再等 12–17 秒。

## 问题清单

### P0：本地仓库从不更新（影响所有 10-09 以后的事件）

`git clone --bare` 不会写入 branch 的 fetch refspec。Albany 和 ali-perf-tests 只有 `+refs/pull/*/head`，Trilinos 和 ali-perf-data 一条都没有。所以 `_fetch()` 虽然在跑，`refs/heads/<branch>` 却一直不动：

| 仓库 | 本地分支 | GitHub |
|---|---|---|
| albany | `73268aa3c`（10-09） | `389cc068e`（10-13） |
| ali-perf-tests | `e1d1b57`（10-06） | `a5caae1`（10-12） |
| ali-perf-data | 10-11 的快照，**没有 `ali/frontier_data`** | 有 frontier 的 LastTest_20261004…16 |
| trilinos | develop 停在 10-09（对象通过 FETCH_HEAD 拿到了，所以 range 查询碰巧能用） | — |

造成的后果：
- 10-14 和 10-16 的事件都出现 "albany: commit not found … 389cc068e"，Albany 一侧的证据全部缺失。直接导致两个 code 场景超时。
- ali-perf-tests 的版本是按"run 开始前 master 上的最后一个 commit"推断的，本地 master 一直停在 10-06。比如 10-13 frontier 那个窗口其实包含 `a5caae1`，报告里却写的是 "unchanged"。`test_definition` 读到的 yaml 也可能是旧版本。
- frontier 的 "last passing value unknown (… not in ali-perf-data)"：文件在 GitHub 上是有的。
- 次要：10-16 是 `389cc068e -> 389cc068e`，本来应该判成 "unchanged"，因为先检查了 commit 是否存在，报成了 "commit not found"。

**修复**：在 `_fetch` 里显式拉取分支，例如 `git fetch origin +refs/heads/<branch>:refs/heads/<branch>`（ali-perf-data 加上 `--depth 1`）。对已有的 clone 补一次 `git config --add remote.origin.fetch …`。`_range_evidence` 里先判断 `base == head`，再去解析 commit。另外加一个测试：fetch 之后 branch ref 必须更新。

### P1-a：没有任何超时控制，会出现"假死"

- `llm.py` 里 `OpenAI(...)` 没有设置 `timeout`，SDK 默认 600 秒，还会重试 2 次，所以一个卡住的免费模型请求最长能挂大约 30 分钟。
- `Agent._ask` 只限制了轮数（12 轮），没有限制总时间。这次实际测到最长 180 秒以上。
- CDash 客户端是 180 秒 × 3 次重试；git fetch 的上限是 1800 秒。

**修复**：`OpenAI(timeout=60, max_retries=1)`；`_ask` 加一个总时限（比如 150 秒），到时间就走 `FINAL_ROUND_PROMPT`，强制模型给出答案；会话摘要也设短超时，或者放到后台做。

### P1-b：模型返回空 `choices` 时直接抛异常，整个回答丢失

REPL 里的 10-14 `/code` 跑了 11 轮之后，OpenRouter 返回了 `choices: null`。`llm.py:91` 直接 `raise RuntimeError`，`ask()` 删掉了这一整轮对话，用户什么都没拿到。

**修复**：遇到空 choices 时重试一次，或者换 fallback 模型。

### P1-c：`/code` 用在和代码无关的问题上会答非所问

"10-07 blake 上一共有多少个 build？"：普通模式 21 秒答出"10 个"。`--code` 模式会强制调用 `show_diff`，模型就被带去分析 PR #1222，155 秒后输出一篇根因分析，始终没回答 build 数量。

**修复**：只在有"已调查且有代码改动"的 range 时才强制读 diff，其余情况只提醒一次；或者允许模型回复"此问题不涉及代码改动"，并把这种情况记录下来。

### P1-d：`test_history` 用短 build 名永远查不到

`list_builds`/`find_tests` 只显示 short_name（`AlbanyPerfTests-gcc-12.2.0-Release-sfad`），工具说明却要求传"list_builds 显示的完整名字"。CDash 实际要的是 `AlbanyPerfTests-Linux-4.18.0-553.77.1.el8_10.x86_64-gcc-12.2.0-Release-sfad`。传短名就返回 "No history"，模型接着编出了"10 天都 NOT_RUN"。用完整名能拿到正确的 10 行历史（已验证）。

**修复**：在 `DayData.test_history` 里用当天 snapshot 把短名映射成完整名；查不到时返回可用名称的列表。

### P2

- **a. `new_failures` 表格的 "code changed" 列不考虑 ali-perf-tests。** I261007-468fb4 显示为 `False`，普通模式下模型只看了这张表，就判断是"环境/基础设施问题"。而 `investigate` 的结果其实明确指出 yaml 改过了。建议加一列 "inputs changed"，或者把 code changed 改成 `inputs`。
- **b. code 模式不要求先调用 `investigate`。** 有一次运行里，模型跳过 investigate，直接沿用记忆里存着的结论去读 diff，所以没看到 "Does the changed code apply" 这一节，也没看到 ali-perf-tests 的配套改动。另一次运行有调用，说明行为不稳定。
- **c. `_complete_answer` 的判断有误。**
  - 读整段 range 的 diff（不传 path）时，记录下来的是 `"… sandialabs/Albany (whole commit)"`，文件名检查永远通不过，所以完整的答案也一定会被追问一次，多花一轮。
  - 传了 `base` 的 range 也被标成 "(whole commit)"，这个标签不对。
  - 600 字符的门槛对中文太高：约 370 字、已经点出文件名的中文回答也会被判为"不完整"。
  - 以上已用 fake LLM 复现，测试文件在 scratchpad 的 `qa/test_qa_codemode.py`，3 个失败。
- **d. "later runs" 会抓取还没结束的今天和未来日期。** 问 10-14 的问题时会去抓 10-15 到 10-17；问 10-16 时会去抓 10-17、10-18、10-19。这些日期 `complete=false`，所以每次都重新抓（今天约 4 秒，未来日期约 0.5 秒），还留下了 `data/Albany/2026-10-18`、`2026-10-19` 两个空目录。建议 lookahead 不超过当前的测试日。

### P3

- `investigate.Judgement.relevance` 的类型是 `str`，模型在里面写了一整段话。建议改成 `Literal["high","medium","low","none"]`。
- 模型手写 `cdash_graphql` 查询时出了 3 次 schema 错误（`nodes` 写成了 `edges`，filters 格式也不对）。可以在工具说明里放一个能用的查询示例。

## 运行正常的部分

- 检测：10-07 的 12 个 PASSED→FAILED 分成 4 个事件，和已知的 ground truth 一致（PR #1222，-0.679586610861 vs -0.686230941085）。
- 审批门：`/approve 999` 和 `/reject abc` 都有提示，REPL 没有崩；`record_conclusion` 不能把事件标成 explained。
- 记忆：会话摘要能写进去，新会话能通过 recall 读到；evidence version 过期 / superseded 的处理有单元测试覆盖。
- 离线模式：没有访问网络，也没有覆盖缓存。
- code 模式的主流程：先强制 show_diff，再追问完整答案，最后列出读过的 diff；从不读代码时会给出警告。
- 并发：4 个进程同时运行，没有出现 SQLite 或 git 锁冲突。

## 没有测到的部分

- paid / opus profile：按约定没有用付费模型，所以 Anthropic 的 cache_control 和预算上限只有单元测试覆盖。
- 写操作工具（rebless / PR）：还没有实现。
- 修好 P0 之后，10-09 以后的事件需要重新测一遍。

## 测试对环境的影响

- `data/agent.db` 已恢复成测试前的备份（integrity_check 结果为 ok）。测试期间写入的笔记、会话和事件都不会留下。
- `data/Albany/` 新增了 10-15 到 10-19 的缓存。其中 10-18、10-19 是空的；10-17 还没结束，以后会自动重新抓取。
- 4 个仓库都执行过 `git fetch`，但因为 P0，没有任何 ref 被更新。核对用的新 clone 放在 scratchpad 里，没有动项目里的仓库。
- 没有改动任何代码，也没有提交。
