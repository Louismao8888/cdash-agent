# 演示脚本：人工 review 一个 failed test（左半屏）

Case：`humboldt-1-10km_cop_fea_np96` @ blake.sandia.gov，2026-10-07 新失败。
结论（录制者自己要先知道）：Albany PR #1222 有意修了 enthalpy 方程（符号修复 + 竖直速度迎风稳定化），数值变了，属于预期变化，需要更新 ali-perf-tests 的 reference；但同一个 yaml 也被 frontier 的 np16 测试使用，不能直接改。

干扰项有两个，人工演示时要真的"被骗一下"再排除，这样才显得人工难：
1. Trilinos 同期也有 commit。
2. ali-perf-tests 前一天晚上刚改了这 3 个测试的 yaml。

预计时长：真实操作 8–12 分钟，剪辑后 2–3 分钟（加速播放，保留每一步的关键画面）。

---

## 0. 录制前准备

- 浏览器：一个干净窗口，只打开 CDash 首页 https://my.cdash.org/index.php?project=Albany 。不要提前打开其他标签页，后面每个标签页都当场点开或输入。
- 旁边开一个文本编辑器（或便签），标题写"笔记"，人工过程中边看边记 commit id 和数值。这个画面很重要：它体现人工要自己在脑子里/纸上拼证据。
- 准备一个计算器（或 Python REPL），第 2 步要现场算差值。
- 浏览器缩放 110–125%，保证录屏里数字看得清。

## 1. 发现失败（约 1 分钟）

1. 在 CDash 首页把日期改成 2026-10-07：地址栏输入
   `https://my.cdash.org/index.php?project=Albany&date=2026-10-07`
2. 停在表格上 2–3 秒，让观众看到满屏红色：blake 的 Debug build Fail 217、frontier Fail 15……（字幕：当天有约 450 个失败，大部分是老问题）
3. 往下找到 **blake.sandia.gov / AlbanyPerfTests-Linux-…-gcc-12.2.0-Release-sfad**，Test → Fail 列显示 `6 +3`。
   字幕："+3 表示比昨天多了 3 个失败——这才是新坏的"
4. 点 `+3` → 打开 build 4254897 的新失败列表，正好 3 个：
   - humboldt-1-10km_cop_fea_np96
   - humboldt-1-10km_cop_if2_slu_np96
   - humboldt-1-10km_cop_fro_slu_np96
5. 笔记里记下：`build 4254897, 3 个 humboldt cop 测试`

## 2. 看失败细节（约 1.5 分钟）

1. 点 `humboldt-1-10km_cop_fea_np96` → https://my.cdash.org/tests/520334455
2. 在输出顶部的 ALBANY banner 里找到版本，笔记记下：
   - `Albany git commit id --- b4846c149`
   - `Trilinos git commit id - ffd857b7afe`
3. Cmd+F 搜 `Response Test`，找到：
   `Response Test 0: -0.679586610861 != -0.686230941085 (rel 1e-05 abs 0.001)`
   下面一行 `Number of Failed Comparisons: 1`
4. 切到计算器现场算：
   - |diff| = 0.006644 → 是绝对容差 0.001 的 6.6 倍
   - rel = 0.006644 / 0.686 ≈ 0.0097 → 是相对容差 1e-5 的约 970 倍
   字幕："不是浮点抖动，是真实的数值变化"
5. 快速打开另外两个测试（520334459、520334460），各搜一次 `Response Test`：这两个是 Test 0 和 Test 1 两个比较都失败（Solution Average -2.094 vs -2.172，Squared L2 Difference 5.21e6 vs 4.68e6）。笔记记下"3 个测试同一类变化"。

## 3. 找最后一次通过，确定 commit 范围（约 1.5 分钟）

1. 回到失败列表，点 `humboldt-1-10km_cop_fea_np96` 那行的 **History**。默认只显示当天，需要手动改：
   - Begin 改成 `2026-10-04`，End 改成 `2026-10-09`
   - 点 `+` 加一个过滤条件：Site is `blake.sandia.gov`
   - 点 Apply
   （或者直接输入这个 URL：
   `https://my.cdash.org/queryTests.php?project=Albany&begin=2026-10-04&end=2026-10-09&filtercount=2&showfilters=1&filtercombine=and&field1=testname&compare1=61&value1=humboldt-1-10km_cop_fea_np96&field2=site&compare2=61&value2=blake.sandia.gov` ）
2. 结果 6 行：10-07、10-08、10-09 Failed；10-04 到 10-06 Passed。
3. 点 10-06 那次 Passed（test 518181694），看 banner：
   - `Albany git commit id --- d0b0c46dd`
   - `Trilinos git commit id - 04d6352f9e5`
   注意：通过的测试 CDash 只保留了开头一小段输出，看不到当时的计算值。（可以加字幕："通过的值看不到，只能假设它等于 expected"）
4. 笔记记下 commit 范围：
   - Albany `d0b0c46dd → b4846c149`
   - Trilinos `04d6352f9e5 → ffd857b7afe`
   字幕："两个仓库都变了，到底是谁？"

## 4. 排除 Trilinos（约 1.5 分钟）

1. 打开 Trilinos 的 compare：
   https://github.com/trilinos/Trilinos/compare/04d6352f9e5...ffd857b7afe
   8 个 commit，大多是 merge。往下翻，找到两个 PR：
   - #15757 "ShyLU: fix memory-leak"：改了 Amesos2 Tacho 的 release 逻辑
   - #15759：只改了测试/CI
   字幕："memory leak 修复一般不会改数值……但不能百分之百确定"
2. 回到第 3 步的 History，打开 10-08 和 10-09 两次失败，各看 banner 和 `Response Test 0`：
   - 10-08：Trilinos `dc7083c3709`，Albany `b4846c149`，值 `-0.679586610861`
   - 10-09：Trilinos `4e0bb348479`，Albany `b4846c149`，值 `-0.679586610861`
   字幕："Trilinos 又变了两次，结果一位都没变 → 不是 Trilinos，是 Albany"
   这一步要靠人自己想到"去看后面几天"，是人工最容易漏的地方。

## 5. 干扰项：ali-perf-tests 的 yaml 改动（约 1.5 分钟）

1. 需要知道 perf test 的输入在 sandialabs/ali-perf-tests 仓库（这个只能靠经验）。打开：
   https://github.com/sandialabs/ali-perf-tests/blob/master/perf_tests/humboldt-1-10km/input_cop_fea.yaml
2. 找到 line 104：`Test Value: -0.686230941085`，和 CDash 里的 expected 一致 → 确认这就是测试定义。
3. 点 History，看到 commit `e1d1b57`，"Remove no-longer available options from yaml files"，2026-10-06 18:04 MDT。
   对比时间：10-06 的 run 是 05:01 EDT，10-07 的 run 是 05:01 EDT → 这个 commit 正好落在两次 run 之间！
4. 点开 diff：删掉了 `Needs Dissipation: true` 和 `Needs Basal Friction: true`。
   字幕："找到了？删了两个物理选项，数值当然会变……？" （故意停顿，制造悬念）
   提示："no-longer available" ——说明这两个选项是因为 Albany 那边删了才删的，要去 Albany 确认。

## 6. 翻 Albany 的 PR（约 2 分钟）

1. 打开 Albany 的 compare：
   https://github.com/sandialabs/Albany/compare/d0b0c46dd...b4846c149
   3 个 commit：
   - 563bbee66 LandIce: minor fixes to temperature equations
   - 0d7f33ea2 LandIce: Cleaning Enthalpy code
   - b4846c149 add Pseudo-transient capability
2. 点其中一个 commit，在 commit 页面上方看到它属于 PR **#1222**，点进去：
   https://github.com/sandialabs/Albany/pull/1222
3. 读 PR 描述（"LandIce: Minor bug- fixes and cleanup of enthalpy problem"，labels: bugfix, enhancement），指出关键几句：
   - "Fixed sign of water content diffusion term"
   - "Fixed stabilization for computing vertical velocity. Now performing upwind integration from bed"
   - "Removed 'Needs Basal Friction' and 'Needs Dissipation' options" → 解释了第 5 步：yaml 改动只是配套清理，删掉的选项原本就默认是 true，不是数值变化的原因
   字幕："yaml 是跟着 PR 删的；真正改变数值的是 PR 本身"

## 7. 看代码（约 2 分钟）

1. 点 PR 的 **Files changed** 标签（28 个文件）。用左侧文件树过滤 `src/landIce/evaluators`。
2. 打开 `LandIce_EnthalpyResid_Def.hpp`，找 `evaluateResidNode` 里的 hunk（@@ -188 / +189 附近）：
   ```
   -    retval -= ... + nu * (1 - scale) * powm6 * rho_w * L * (phiGrad...*wGradBF...
   +    // Water-content diffusion, -div(nu rho_w L grad(phi)) (weak form).
   +    retval += nu * (1 - scale) * powm6 * rho_w * L * (phiGrad...*wGradBF...
   ```
   字幕："水含量扩散项的符号从 -= 改成 += —— 直接改变 enthalpy 解"
   cop（coupled）测试用的问题是 `LandIce Stokes FO Thermo Coupled 3D`，含 `LandIce Enthalpy`，正好走这段代码（可以切回 yaml 第 6、36 行给观众看）。
3. 打开 `LandIce_w_Resid_Def.hpp`：新增 `upwind = p.get<bool>("Upwind Integration From Bed")`，竖直速度计算方式变了。
4. 往下翻到 tests 目录：PR 自己改了 9 个 Albany 测试的 `Test Value`（例如 `tests/landIce/FO_Thermo/input_FO_Thermo_Humboldt_lubricated.yaml`、`input_FO_Thermo_wet_bed_test.yaml`）。
   字幕："作者自己更新了 Albany 内部测试的参考值 → 数值变化是有意的；但 ali-perf-tests 的参考值没人更新"

## 8. 检查影响范围（约 1 分钟）

1. 准备更新 `input_cop_fea.yaml` 的 Test Value 之前，先查谁还用这个文件。在 CDash Query Tests 里按名字前缀搜 10-07 所有机器：
   `https://my.cdash.org/queryTests.php?project=Albany&date=2026-10-07&filtercount=1&showfilters=1&field1=testname&compare1=63&value1=humboldt-1-10km_cop_fea`
   （compare1=63 是 "contains"，已验证可用：6 条结果）
2. 结果里：blake np96 Failed；pm-cpu np256、pm-gpu np8 是 Not Run（Fixture dependency failed，另一个问题，这次不管）；frontier 上的 `humboldt-1-10km_cop_fea_np16` 是 **Passed**。打开最后这个看 banner：Albany 是 `94618f897`，还是旧代码。
   字幕："直接改 reference，frontier 明天就会坏"

## 9. 写结论（约 30 秒）

在笔记里打出结论（这段画面保留原速，和右边 agent 的结论卡片对照）：

> 原因：Albany PR #1222（d0b0c46dd → b4846c149）有意修改了 enthalpy 方程（扩散项符号、竖直速度迎风积分），3 个 humboldt cop 测试的数值随之改变。
> 排除：Trilinos（10-08、10-09 Trilinos 变了，结果不变）；ali-perf-tests e1d1b57（只是删掉 PR 中已移除的选项）。
> 建议：更新 ali-perf-tests 中 3 个 yaml 的 Test Value；但 input_cop_fea.yaml 也被 frontier np16（旧 Albany 94618f897）使用，需要协调。

人工需要的知识点（可以在视频结尾列出来，和 agent 对比）：
- 知道看 `+3` 而不是总失败数
- 知道 CDash 的 History 默认只看一天，要手动改日期范围
- 知道看后续几天的数值来区分 Albany 和 Trilinos
- 知道 perf test 的定义在另一个仓库 ali-perf-tests，而且它的 commit id 不出现在日志里，只能按时间推
- 知道去查共享同一个 yaml 的其他机器

---

## 右半屏（agent）对照

详细步骤见 [demo-agent-side.md](demo-agent-side.md)。

1. GUI 侧栏点 New failures today → 点 incident `I261007-151b58`（展示比较表，不调用模型）
2. 打开 Read code 开关，问：`Why did the three tests in I261007-151b58 start failing, and which change caused it?`
3. 工具调用一行一行出现（get_incident → investigate → show_diff …），最后出现结论卡片：PR #1222、符号修复的 diff、排除 Trilinos 的理由、frontier 共享文件警告。

剪辑建议：左右同时开始；右边在 1–2 分钟内出结论后定格，左边继续加速播放到第 9 步，最后两边结论并排。
