# CDash 问答 Agent（Albany）

选一个日期，自动从 [my.cdash.org](https://my.cdash.org/index.php?project=Albany) 拉取当天所有 build 和 test，然后通过 [OpenRouter](https://openrouter.ai) 上的模型对这些数据问答。

## 运行

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export OPENROUTER_API_KEY=sk-or-v1-...      # 不要写进代码或提交到仓库
.venv/bin/python agent.py --date 2026-10-03
```

- REPL 内命令：`/date YYYY-MM-DD` 切换日期，`/refresh` 重新拉取，`/reset` 清空对话，`/quota` 查看今天剩余的免费请求次数，`/quit` 退出。
- 单次提问：`.venv/bin/python agent.py --date 2026-10-03 -q "今天哪些性能测试失败了？"`
- 推理强度：`--effort low|medium|high|xhigh|max`（默认 medium）。
- 每个回答后会显示实际回答的模型、token 用量和费用（免费模型为 $0）。

### 模型（默认免费，不需要 credit）

- 默认主模型 `nvidia/nemotron-3-ultra-550b-a55b:free`。主模型报错或被限流时，OpenRouter 会依次尝试 `nvidia/nemotron-3-super-120b-a12b:free` 和 `qwen/qwen3.8-27b:free`（`--fallback-models` 可改，传 `''` 关闭）。
- 换模型：`--model <id>`（或环境变量 `OPENROUTER_MODEL`）。免费且支持 tools 的模型可以在 [openrouter.ai/models](https://openrouter.ai/models?max_price=0&supported_parameters=tools) 里筛选。
- 免费额度：每分钟 20 次请求，从未充值的账户每天 50 次（充值过 $10 以上为 1000 次），每天 00:00 UTC 重置。agent 每做一轮工具调用就算一次请求，一个问题通常要 3–10 次。
- 如果报 404 "data policy"，到 [openrouter.ai/settings/privacy](https://openrouter.ai/settings/privacy) 打开允许免费模型的数据选项，或换一个模型。
- 只拉数据、不调用模型：`.venv/bin/python snapshot.py 2026-10-03`

## 结构

| 文件 | 作用 |
|---|---|
| `cdash_client.py` | CDash GraphQL 客户端（只读，公开项目无需登录） |
| `snapshot.py` | 拉取某个 CDash 测试日的全部数据，缓存到 `data/Albany/<date>/` |
| `daydata.py` | 在快照上做查询、过滤、跨天比较，输出给模型的紧凑文本 |
| `tools.py` | 把查询函数包装成 OpenAI function-calling 格式的工具（JSON schema 由函数签名和 docstring 自动生成） |
| `agent.py` | OpenRouter（OpenAI 兼容接口）上的工具调用循环和命令行 |

**测试日的定义**：项目 `nightlyTime` 为 21:00 America/New_York，所以日期 D = D-1 21:00 到 D 21:00（美东时间），与 CDash 网页上 `date=D` 的内容一致。

**每天的数据**（约 8 秒、28 个 build、1100+ 个 test）：
- build：site、OS、configure 命令和日志、编译错误样本、test 计数、Albany/Trilinos commit（从程序启动 banner 中解析）
- test：状态、details、耗时、CDash 历史均值和标准差、label、measurement、完整输出
- site 硬件信息（CPU 型号、核数、内存）

**Agent 工具**：`list_builds`、`get_build`、`get_configure_log`、`find_tests`、`get_test`（支持 grep 输出）、`search_outputs`（在当天所有输出中正则搜索）、`slow_tests`、`test_history`（实时查询某个测试过去 N 天的耗时和 commit）、`compare_with_date`（与另一天做 diff）、`cdash_graphql`（只读 GraphQL，兜底用）。

新增工具：在 `tools.py` 的 `make_tools` 里写一个带类型标注和 docstring（含 `Args:`）的函数，加上 `@tool`，放进返回列表即可。

## 实现细节

- Claude 等推理模型在工具调用之间需要把 `reasoning_details` 原样传回，`agent.py` 已处理。
- 对 `anthropic/` 和 `google/gemini` 模型，system prompt 加了 `cache_control`，工具定义和当天概览会被缓存，多轮工具调用更便宜。
- 某次请求失败时，这一轮未完成的对话会被丢弃，下一个问题从干净的历史开始。

## 数据限制

- CTest 会把**通过**的测试输出截断到 1024 字节，所以 Teuchos timer、迭代次数、内存报告只在**失败**的测试里有。对通过的测试，性能数据只有总耗时。
- Perlmutter 上 Cray MPICH 会先打印一大段环境变量，导致通过的测试连 banner 都被截掉；这时 commit 取自同一 build 中失败测试的 banner（取众数），有些 build 因此没有 commit 信息。
- `cdash_mean_s` / `cdash_std_s` 是 CDash 自己维护的滑动统计，只能作为粗略基线；要判断是否真的变慢，用 `test_history`。
