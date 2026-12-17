# v2 进度断点（2026-12-17 上午，继续开发中）

## 当前状态

- 项目：`E:\deepseekharness\mahjong-soul-assistant-v2`
- 环境：`.venv`（Python 3.12.16），GPU 可用（CUDAExecutionProvider）。
- 第三方模型：`third_party/pjura-mahjong-soul-vision`（Apache-2.0）、`third_party/mortal`（AGPL-3.0-or-later）、`third_party/libriichi`（AGPL-3.0-or-later，当前为 Majan 同版本运行库）。
- 范围：只做本地视觉 + Mortal 决策；**不加入 DeepSeek 复盘/顾问**；最终独立桌面版必须安装在 E 盘，桌面仅保留启动快捷方式。
- 安装：当前已安装版为 `E:\deepseekharness\MahjongSoulAssistantV2\MahjongSoulAssistantV2.exe`；桌面 `雀魂助手.lnk` 已切换到该 v2 可执行文件（旧 v1 快捷方式备份为 `scratch/雀魂助手-v1-backup.lnk`，旧 v1 安装目录 `E:\deepseekharness\MahjongSoulAssistant` 保留供回退）。
- 最新验证：`pytest -q` → **87 passed, 1 xfailed**（约 107 秒；xfail 为右家 5p6p7p 小牌发白透视的已知分类限制），监控/截图分析失败时会把失败帧、异常堆栈与 snapshot JSON 写入安装目录 `logs`（`analysis-error-*` / `vision-error-*` / `screenshot-error-*`）。
红五归一同时覆盖“重复红五降级”和“四张普通五补回一张红五”两种物理计数异常。
以下功能均已覆盖测试：
  - 立直/吃牌多方案：`reach` 候选在 `MortalSnapshotEngine` 中会重放 `state.update(reach)` 并再次推理，只从合法立直打牌中选最优项，候选/主建议直接显示“立直 打 X”；真实用户 1920 帧 `game-live-user-riichi-multi-1920.png`（立直后合法 2s/3s 两种打牌）推荐“立直 打 3s”。吃牌候选标签附带实际手牌用牌组合，例如“吃 5m 用 3m 4m”，多个组合按 q 值排序可区分（`test_chi_labels_distinguish_consumed_combinations`、`test_reach_recommendation_names_followup_discard`、`test_user_riichi_frame_reports_concrete_followup_discard`）。
  - 审计修复：`call_discard` 最新叫牌改为 `melds[0][0]`；碰按钮填充门槛 0.30→0.25；顶部立直棒区域扩大；`call_discard` 不再要求 OCR 倒计时非空。新增 3 项测试。
  - 小分辨率帧识别前会归一化到 1920 宽；1280×720/1600×900 的实时吃牌与 call-discard 场景通过回归（`test_small_capture_is_normalized_to_training_scale`）。仅荣和提示（动作裁剪为 `win`）可解析真实荣和+吃帧的 6m 目标并交由 Mortal 得出荣和（`test_win_only_prompt_resolves_ron_target`）；结算画面正确归类为无牌桌（`test_result_screen_is_reported_as_no_table`，fixture `game-live-result-1364.png`）。离开/自动摸切弹窗通过弹窗文字 OCR（`HudReader.has_away_dialog`）归类为“未到己方回合”，不再给出过期建议（fixture `game-live-away-1920.png`，`test_away_auto_play_dialog_is_reported_as_not_our_turn`）。
  - Majan `recognition-errors` 语料 166 张 1920×1080 参考帧复扫：**161 帧可生成快照、161 帧全部通过 Mortal 引擎**；失败 5 帧 = 自家副露动画过渡 4、未到己方回合 1（结果见 `scratch/reference-eval-final2.json`；该语料不纳入测试套件）。重复红五冲突 4 帧已由 `_limit_red_fives` 修复并新增回归（`test_duplicate_red_fives_are_demoted_before_evaluation`）。低置信度高亮尾牌重试（0/90/180/270 朝向 + 按钮/暗手候选校验）修复了 3 张 chi 目标误判（`game-live-reference-chi-0010-1920.png`）；低置信度/被遮挡的对手暗杠动画帧（action-0016/0017/0018/0024）由两档阈值、landscape 牌框过滤与 `_low_confidence_kan_tiles` 恢复（`game-live-left-kan-lowconf-1920.png`、`game-live-left-kan-partial-1920.png`，`test_low_confidence_occluded_kan_is_recovered`、`test_partially_confident_kan_is_recovered`）。
  - pjura 牌面分类：4 张 fixture 共 54 个 crop，54/54；GPU 也可用。
  - SnapshotBuilder → libriichi `PlayerState.from_snapshot` → Mortal ONNX 的完整链路。
  - 手牌、宝牌、四家牌河（4×6 槽位网格 + 牌面组件精修）、自家吃/碰（含重叠组件拆分）、吃牌响应、碰牌响应及唯一来源推断。
  - 对手副露：按参考 1366/1920 三段边家副露区旋转后用 pjura 分类；左家三张發碰已由参考截图 fixture `game-live-reference-reaction-1920.png` 验证并进入 Mortal 快照。左家多副露（1s 碰 + 2p 暗杠）与单独 2p 暗杠已完成：`game-live-left-ankan-1920.png`（同时验证牌河 2p 按已见四张约束改读 4p）和 `game-live-left-pon-kan-1920.png`。右家/上家副露真实 fixture 已完成（`tests/test_opponent_meld_real.py`）：`game-live-real-right-tonpon-1364.png`（右家东碰）、`game-live-real-right-7m-top-8m-left-melds-1920.png`（右 7m 碰、上 8m 碰、左 3s 碰 + 2p3p4p 吃）、`game-live-real-right-567p-top-345s-1920.png`（上家 3s4s5s 吃；右家 5p6p7p 为已知 xfail）、`game-live-real-left-riichi-top-chunpon-self-2meld-1882.png`（上家红中碰）。四张同牌的自家/对手副露组：含横置牌时生成 `kakan` 事件并通过引擎验收，四张全竖直保持 `ankan`；左家真实 3s 加杠 fixture `game-live-real-left-kakan-3s-1920.png` 已由“首张横置牌”几何回退与 Mortal 引擎验收（`test_left_open_kan_3s_is_emitted_as_kakan`）；右/上家仍无真实横置加杠 fixture；单帧对手碰的 target 目前是占位合法值。自家 1p 副露的嵌套白点组件已过滤（`test_self_pon_1p_ignores_nested_white_dot_components_and_evaluates`）。
  - 立直棒：`vision/riichi.py` 按 1366/768 顶部/右侧固定区检测默认样式白色棒；顶部区域扩大并实测 `game-live-real-top-riichi-6m-1364.png`。对手的红色圆点条件过滤中心亮边框等假阳性（`game-live-reference-opponent-riichi-1920.png`）；自家立直由侧向河牌 `riichi-dev` 增量检测并进入 Mortal（`game-live-reference-riichi-1920.png` 验证，`test_own_riichi_tile_is_detected` 等）。非默认立直棒尚未实现。
  - 响应目标：`vision/reaction.py` 的 `find_highlighted_discard` 对三家河尾（最后一张）计算绿色高亮环像素并选最强目标，支持限定座位和候选牌集合；单一 `chi` 提示只检查左家河尾，且高亮目标必须属于按钮语义与暗手推得的候选牌集合，避免非候选河尾的更强高亮抢占。`game-live-1920-chi`（左家河尾 5p）、`game-live-pon-1364`（上家河尾 5z）、`game-live-reference-reaction-1920`（左家河尾 3s，参考面板“吃 三索”）、真实捕获 `game-live-chi-live-1920`（左家河尾 6p）均验证；河牌读取已改为 4×6 槽位网格（0/270/180/90 旋转）+ 最近白色牌面组件精修，`game-live-ron-chi-1920` 的河尾 6m 与荣和约束修正继续通过。响应按钮颜色用 hue 区分 `win`/`reach`（reach 为橙色 hue≥7），`test_reach_prompt_is_not_reported_as_a_win_prompt` 验证立直提示不会被当作和牌。`state/offers.py` 的暗手候选约束（吃/碰/杠/荣和）会校验或修正高亮结果：真实“吃+和”帧 `game-live-ron-chi-1920` 中河牌检测误报尾部 4z，按吃+荣和的交集中的 6m 修正目标河尾并得到荣和推荐（`test_chi_win_prompt_disambiguates_highlight_artifact_with_hand_constraints`）。未测量色/通用 `prompt` 鸣牌按钮（例如杠）按吃/碰/杠候选并集推断，再由 Mortal 的合法动作掩码裁决；`test_generic_call_prompt_allows_chi_pon_and_kan_candidates` 与 `test_generic_call_prompt_uses_engine_legal_actions` 覆盖，UI 对暗杠/加杠/立直/自摸显示对应提示。
  - 摸牌判断（任意位置升高牌 + 右端空位）、行动计时器（含 `5+20` 这类带奖励秒数的房间倒计时；只取 `+` 前的实时秒数，修复漏判 `call_discard`）。
  - 无摸牌但计时器可见且有自家副露时的 `call_discard`，`last_call` 可用。
  - 非零供托/本场（`hud-honba-kyotaku-1364.png` 实测 1 供托 / 3 本场）。
  - 比赛类型（四人东/四人南）。
  - 桌面 UI：独立 PySide6 窗口（自动监控/单帧分析/固定截图分析）、`ui_format.py` 展示文本与候选卡、`capture.py` 窗口客户区抓取（WGC + PrintWindow 回退）、`cli.py` 的 `capture`/`analyze`。窗口几何、置顶、透明度（55%–100%）已保存到 QSettings，控制按钮有悬停提示。真实 1920×1080 友人场 CPU 对局已验证连续自动监控：己方回合显示“打三筒”并随读取刷新（余62→余42），CPU 回合计时切换到“等待你的回合…”。修复后真实对局中捕获的“吃”提示（`live-reaction-110802.png`、`live2-reaction-111655.png`）源码版 UI 显示“跳过”响应建议（`scratch/desktop-v2-live-response-verified.png`）。PyInstaller one-dir 打包已完成（`dist\MahjongSoulAssistantV2\MahjongSoulAssistantV2.exe`）；打包版截图模式和普通回合自动监控已验证，打包版自动监控也在真实“吃”提示中显示“跳过”（`scratch/desktop-v2-packaged-live-response.png`）。更长时间/更多提示类型的打包版自动监控仍待继续验证。大厅/房间等无牌桌画面现在返回“未识别到对局牌桌”并显示等待；瞬态读取错误经 3 次连续失败才报错（`tests/test_monitor.py`）。
  - HUD 性能：PP-OCR recognition-only 紧凑 crop + 慢速回退；暖机单帧 `SnapshotBuilder.read` 0.33–0.46s，首次读取 1.39s，冷启动 CLI 到建议 3.77s（此前 19.26s）。

## 关键文件

- `src/mahjong_v2/runtime.py`：NVIDIA DLL 路径准备 + onnxruntime GPU 初始化。
- `src/mahjong_v2/vision/pjura.py`：牌面分类封装与红五后处理。
- `src/mahjong_v2/vision/layout.py`：手牌/宝牌/牌河/自家与对手副露/HUD/计时器/计数/比赛类型。
- `src/mahjong_v2/vision/riichi.py`：默认样式立直棒检测（白棒 + 红点）。
- `src/mahjong_v2/vision/reaction.py`：响应高亮河尾定位（绿色发光环）。
- `src/mahjong_v2/state/snapshot.py`：把一帧画面变成 Mortal 可见快照。
- `src/mahjong_v2/state/offers.py`：从暗手与按钮语义推断被鸣出/荣和牌的候选集合。
- `src/mahjong_v2/engine/mortal.py`：Mortal ONNX 动作解码与评估。
- `src/mahjong_v2/capture.py`、`src/mahjong_v2/cli.py`、`src/mahjong_v2/app.py`：抓屏、命令行、桌面 UI。
- `tests/`：81 项测试（另 1 项 xfail）和 fixture（含合成 `game-step-now-call-discard.png`、`hud-honba-kyotaku-1364.png`、`game-live-pon-1364.png`、`game-live-ron-chi-1920.png`、`game-live-chi-live-1920.png`、`game-live-reference-call-discard-1920.png`、`game-live-friendlobby-1920.png`、`game-live-left-ankan-1920.png`、`game-live-left-pon-kan-1920.png`、`game-live-left-kan-lowconf-1920.png`、`game-live-left-kan-partial-1920.png`、`game-live-pon-chi-banner-1920.png`、`game-live-real-top-riichi-6m-1364.png`、`game-live-real-right-tonpon-1364.png`、`game-live-real-right-7m-top-8m-left-melds-1920.png`、`game-live-real-right-567p-top-345s-1920.png`、`game-live-real-left-riichi-top-chunpon-self-2meld-1882.png`、`game-live-real-left-kakan-3s-1920.png`、`game-live-user-riichi-multi-1920.png` 与参考项目 demo 截图裁剪）。

## 继续事项

1. 先跑一次 `pytest -q` 确认环境；查看 `git log`/`git status`。
2. 对手副露：左家多副露/暗杠、右家东碰、右 7m 碰、上 8m/红中碰、上 3s4s5s 吃等真实 fixture 已完成；右家 5p6p7p 已知 xfail，仍需真实横置加杠/自家暗杠/大明杠 fixture 与稳定动画帧。推断对手副露被叫牌来源（当前碰的 target 为占位）。
3. 杠的完整类型：已实现并测试自家/对手四张同牌 ankan、横置牌的 kakan 事件（单帧无法区分加杠与大明杠）与牌河可见计数约束；还需要真实横置牌 fixture、daiminkan 区分、杠后岭上/吃碰杠响应、以及杠过渡动画中的稳定识别。
4. 大明杠/加杠真实 fixture 与端到端验证；多个对手河牌同时有响应时的高亮/箭头联合判定；非默认立直棒。
5. 立直状态（自身/对手）、立直后见逃/临时振听、对手鸣牌、累计状态与回复。
6. 真实碰/杠/荣和提示的连续监控验收、打包版自动监控实时响应的长效验证。最终 E 盘安装与桌面快捷方式更新已完成（见顶部“安装”条目）。
7. 当前 HUD 的快速路径已使用 recognition-only OCR 并保留检测回退；继续获取 1364/1920 标准模式 fixture，并注意 `game-step-now.png` 本身是“宝牌双刃”活动模式（额外宝牌，不能直接做 Mortal 端到端样本）。

## 最新安装版验收

- 提交 `a8f185b` 的 E 盘安装版已在真实 1920×1080 友人场 CPU 对局中完成自动监控响应验收：13:19:09 左家 8m“吃”提示帧（`scratch/round17-reaction-131909.png`）出现后，UI 约 2 秒内显示“跳过 99.2% / 吃八万 0.8%”（`scratch/round17-ui-plus2.png`、`scratch/round17-ui-strategy-crop.png`、`scratch/round17-ui-candidates-crop.png`）；提示超时/离开弹窗时恢复“等待你的回合…”。
- 当前安装版由 `de542a8` 重新打包，PyInstaller one-dir 二进制 `E:\deepseekharness\MahjongSoulAssistantV2\MahjongSoulAssistantV2.exe`（SHA256 `A6F745C6587383CECABE971982EEFE37CF790ACDE98FC968EF835D0688B15C63`）；真实用户四副露（两张手牌加 3m4m5m 吃、7p 碰、1s2s3s 吃、北加杠）帧 `scratch\user-live-meld-client.png` 已通过安装版 `--screenshot` 验证为正常解析并显示“打九万”（`scratch\desktop-v2-installed-fourmelds-panel.png`），且四副露/开放副露局面不会再把该玩家标为立直；用安装版 `--screenshot` 验证真实用户立直帧 `game-live-user-riichi-multi-1920.png`，主建议显示“立直 打 三索”、详情“立直后推荐：打 三索”，候选含“立直 打 三索 / 打 三索 / 打九万”等（证据 `scratch/desktop-v2-installed-riichi.png`）；真实吃牌 fixture 的候选标签已区分具体用牌组合（如 `game-live-1920-chi.png` 为“吃 5p 用 4p 6p”，`game-live-chi-live-1920.png` 为“吃 6p 用 4p 5p”）。此前 `ed71c83` 用安装版验证了 1882 自碰 1p 帧显示“打二索”（`scratch/desktop-v2-installed-201p-2.png`）和左家 3s 加杠帧显示“跳过 68.8% / 吃一万 31.2%”（`scratch/desktop-v2-installed-kakan.png`）；当前源码/安装版（应用代码）为 `de542a8`，包含右/上家副露、唯一候选回退、16:9 归一化、审计修复、自家 1p 嵌套白点过滤、左家 3s 加杠识别、自家四副露解析、开放副露立直一致性保护与重复红五归一（166 帧参考语料 161 readable / 161 engine-ok），pytest 87 passed、1 xfailed（xfail 为右家 5p6p7p 已知限制）。

## 恢复命令

```powershell
cd E:\deepseekharness\mahjong-soul-assistant-v2
$env:PYTHONPATH = "src"
.\.venv\python.exe -m pytest -q
```

## 版本管理

- 该目录已初始化本地 Git 仓库并提交断点（不提交 `.venv`、`scratch`、`third_party` 大模型文件；它们仍保存在本机工作区）。
