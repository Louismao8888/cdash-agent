# 演示脚本：agent 分析同一个 failed test（右半屏）

Case 和左半屏相同：incident `I261007-151b58`（blake 上 3 个 humboldt cop 测试，2026-10-07 新失败，根因 Albany PR #1222）。
人工流程见 [demo-manual-review.md](demo-manual-review.md)。

要展示的核心：**选中 → 用英文问一句 → 1–2 分钟内出带证据的结论**。结论要覆盖人工花 10 分钟才拼出来的每一条证据，再加上人工最容易漏的共享文件警告。

界面和提问都用英文：GUI 默认就是英文界面；模型用提问的语言回答，所以回答也是英文。下面写的按钮名都是英文界面上的文字。

预计时长：选 incident 约 20 秒（没有调用模型）；提问后工具调用和回答 1–2 分钟；讲解结论卡片 30–60 秒。

---

## 0. 录制前准备（不出镜）

### 0.1 清理数据库里的旧结论和记忆（必须做）

**为什么要清理**：`data/agent.db` 里存着以前分析的结果。这些会出现在两个地方：

| 表 | 内容 | 会出现在哪里 |
|---|---|---|
| `incidents.conclusion` / `status` | 这个 incident 已经是 `needs-human`，结论里写着 "…Albany PR #1222…" | incident 卡片上的 "Conclusion so far"，以及模型的 system prompt |
| `decisions` | 以前的确认/标记记录 | system prompt 里的 "Recent human/agent decisions" |
| `sessions.summary` | 以前会话的摘要，其中 4 条提到了 #1222 | system prompt 里的 "Previous session summary" |
| `notes` | 笔记（目前为空） | system prompt 里的 "Notes to remember" |

不清理的话，模型等于已经被告知答案，观众也会在卡片上直接看到结论。

脚本 [demo_reset.py](../demo_reset.py) 只清这四项。incident 列表、transitions、调查缓存、HTTP 缓存和费用记录都保留，所以演示仍然很快，预算上限也照常算上以前的花费。

**步骤**（在项目根目录执行）：

1. **先关掉 GUI**（在运行 GUI 的终端里按 Ctrl+C）。GUI 退出时会把这次会话的摘要写进数据库；如果先清理再关 GUI，摘要会重新写回去。

2. 看看现在模型能看到什么：
   ```bash
   .venv/bin/python demo_reset.py --check
   ```
   应该看到类似 `incident conclusions 1`、`decisions 3`、`session summaries 6`。

3. 备份并清理：
   ```bash
   .venv/bin/python demo_reset.py
   ```
   - 第一次运行会把原数据库复制到 `data/agent.db.before-demo`。
   - 之后再运行不会覆盖这个备份，所以每次重录前都可以放心重复执行。
   - 输出的 `after:` 下面应该全是 0。

4. 启动 GUI（见 0.3），录制。

5. **每录一遍都要重复第 1、3 步**（先关 GUI，再运行 `demo_reset.py`）。上一遍的回答会把结论写回 incident，GUI 退出时还会写会话摘要。

6. 全部录完，关掉 GUI，恢复原来的数据：
   ```bash
   .venv/bin/python demo_reset.py --restore
   ```

（脚本我在数据库的副本上测过：清理后 system prompt 里不再出现 #1222，`--restore` 能完整恢复。真实的 `data/agent.db` 我没有动过。）

### 0.2 选模型

- 免费模型（默认 `nvidia/nemotron-3-ultra-550b-a55b:free`）：不花钱，但慢，有时不调用 `final_answer`，这时只有正文、没有结论卡片。用来彩排。
- 正式录制建议用 `--profile paid`（Sonnet 5.5）：快、稳定，结论卡片完整。一次提问大约几美分，远低于每次会话 $2 的上限。

### 0.3 启动 GUI

```bash
.venv/bin/python gui.py --date 2026-10-07 --offline --profile paid
```

- `--offline`：只用本地缓存的 CDash、GitHub 和 git 镜像数据（10-07 的数据都已缓存）。录制时不会因为网络或 GitHub 限额卡住。
- 打开 http://127.0.0.1:8080 。我测试时 8080 被占用过；如果已经有一个 GUI 在跑，先关掉它，或者加 `--port 8081`。
- 终端里出现 `NiceGUI ready to go on http://127.0.0.1:8080` 就说明启动好了。
- 顶栏显示 `paid · anthropic/claude-sonnet-5.5`、`0 calls`、`session $0.0000`。

### 0.4 页面状态

1. 确认界面是英文。如果顶栏按钮显示的是 `EN`，说明现在是中文界面，点一下切回英文；英文界面下这个按钮显示 `中文`。
2. 点顶栏右边的 ↺（Clear the conversation）。GUI 刷新页面后会保留对话，不清空的话会显示上一遍的内容。
3. 半屏宽度（约 640px）下左侧栏是覆盖层：点 ☰ 打开，点右边灰色区域关闭。
4. 如果底部输入框突然占满整个屏幕（页面在很窄的窗口里首次加载时会这样），刷新一下页面。
5. 浏览器缩放 110–125%，和左半屏一致。

---

## 1. 选择要分析的 task（约 20 秒，没有调用模型）

1. 点 ☰ → 点侧栏顶部的蓝色按钮 **New failures today**，再点灰色区域关掉侧栏。
2. 主区域出现卡片 **New failures on 2026-10-07 · deterministic, no model call**：
   - 统计：`451 failed`、`12 new`、`437 still failing`、`3 fixed`
   - 4 个 incident，第一个是 `I261007-151b58  numerical  3 tests · AlbanyPerfTests-gcc-12.2.0-Release-sfad @ blake.sandia.gov`
   字幕："左边要在一屏红色里找 `+3`；这里一键得到当天 12 个新失败，分成 4 组"
3. 点 `I261007-151b58` 那一行 → 出现 **Incident I261007-151b58** 卡片：
   - albany `d0b0c46dd → b4846c149`，trilinos `04d6352f9e5 → ffd857b7afe`
   - 按钮：Investigate code / Ask the agent why / Confirm cause / Dismiss
   - 点开第一个测试 `humboldt-1-10km_cop_fea_np96`：
     - Last pass 2026-10-06（test 518181694）→ First fail 2026-10-07（test 520334455）
     - 比较表：`Response Test 0 (Solution Average) | -0.679586610861 | -0.686230941085 | 6.64× tol`
     - Later days：`… identical computed values on later days although Trilinos changed … points to the Albany change`
   字幕："左边第 2–4 步（找数值、算容差、翻历史、排除 Trilinos）这里已经摆好了"
   **检查**：卡片上不能有 "Conclusion so far" 这一行；有的话说明 0.1 没做或者做的时候 GUI 还开着。

（可选）**Investigate code** 也不调用模型，会显示 PR 排名（Albany #1222 得分 8.0，Trilinos #15757 得 4.0、#15759 得 -3.0）、yaml 定位和 frontier 共享文件警告。但这样会提前把答案露出来，正式录制建议跳过。

## 2. 在 chat 里问一句（核心镜头）

1. 打开输入框右边的 **Read code** 开关。字幕："要求模型必须真的读 diff，不能只看 PR 标题"
2. 在输入框里输入下面这句，然后按 Enter：
   ```
   Why did the three tests in I261007-151b58 start failing, and which change caused it?
   ```
   备选（更短，适合字幕）：
   ```
   What broke I261007-151b58, and why?
   ```
   也可以直接点 incident 卡片上的 **Ask the agent why**，它会在 Read code 模式下自动发出 "What caused incident I261007-151b58?"。不过需求是"在 chat 里问一句"，打字更直观。
3. 问题出现在对话里，带 `</> code mode` 标记；下面出现 **Working…** 展开区，工具调用一行一行出现（转圈 → ✓）。典型顺序（模型可能略有不同）：
   - `get_incident` → 数值、commit 对（对应左边第 2–3 步）
   - `investigate` → 三个仓库的 commit、PR 排名、yaml 定位、共享文件（对应左边第 4–6 步、第 8 步）
   - `show_diff` → 读 PR #1222 的代码（对应左边第 7 步；Read code 模式下必须有这一步）
   - `final_answer` → 交回结构化结论
   录制时点开 `show_diff` 那一行停 2 秒，让观众看到 `LandIce_EnthalpyResid_Def.hpp` 里 `retval -=` 改成了 `retval +=`。

## 3. 结论卡片（约 30–60 秒讲解）

从上到下：

1. **结论卡片**：
   - 标题：一句话摘要，右上角 `Confidence: high`（期望）
   - **Proposed cause:** Albany PR #1222 修改了 enthalpy 方程（扩散项符号、竖直速度迎风积分），数值变化是有意的
   - **For a human to decide:**（橙色框）要不要在 ali-perf-tests 里接受新的 reference 值；input_cop_fea.yaml 也被 frontier np16 使用
   - **Evidence**：一排可点的标签（CDash test 520334455、GitHub PR #1222 等）
   - 按钮：**Confirm this cause** / View incident / Dismiss
2. 正文（Markdown）：完整推理。
3. 底部 **Code read**：绿色标签列出实际读过的 diff。
4. 顶栏的调用次数和费用会更新，鼠标悬停能看到这一问的 token 明细，可以给一个"这一问花了几美分"的特写。

录完对照左边第 9 步的人工结论检查（缺了就重录，或者换 paid 模型）：
- [ ] 原因是 Albany PR #1222，而不是 Trilinos
- [ ] 排除 Trilinos 的理由：之后几天 Trilinos 变了，计算值不变
- [ ] ali-perf-tests 的 e1d1b57 只是配套删除选项
- [ ] 读了 `LandIce_EnthalpyResid_Def.hpp` 或 `LandIce_w_Resid_Def.hpp`
- [ ] 有 frontier `humboldt-1-10km_cop_fea_np16` 共享 yaml 的警告

## 4. 人工把关（约 10 秒，收尾镜头）

点 **Confirm this cause** → incident 状态变成 `explained`。
字幕："模型自己只能标 needs-human，确认这一步永远由人来做"

（rebless / PR 写操作工具还没做，这里不要演示批准写操作。）

---

## 剪辑建议

- 左右同时开始。
- 右边第 1–3 步原速（约 2 分钟）。等待超过 20 秒的部分可以 2 倍速，但要在角落标 "2×"。
- 右边出结论后定格在结论卡片上，角落放计时器（例如 `01:48`）；左边继续加速播放到人工第 9 步（`~10:00`）。
- 结尾两边结论并排，把右边的 Evidence 标签和左边打开过的标签页一一对应。

## 每一遍录制的检查清单

- [ ] 关掉 GUI → `demo_reset.py` → `after:` 全是 0
- [ ] 启动 GUI，顶栏的 profile 和模型正确
- [ ] 界面是英文，对话已清空（↺）
- [ ] incident 卡片上没有 "Conclusion so far"
- [ ] Read code 开关已打开
- [ ] 全部录完：关掉 GUI → `demo_reset.py --restore`
