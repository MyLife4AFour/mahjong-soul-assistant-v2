# 雀魂助手 v2（本地视觉 + Mortal）

全新的本地版本。目标是在本机硬件条件下做出最好用的雀魂助手；v1 的手写模板/OCR 感知链和规则启发式只作为参考，不再作为最终架构。

## 组成

- `pjura`：本地视觉牌面分类（pjura/mahjong_soul_vision，Apache-2.0，34 类基础牌；赤五由颜色后处理）。
- 局面感知：截图抓取、窗口/分辨率校准、牌河、副露、HUD、响应提示。
- Mortal：本地 Mortal3 ONNX + libriichi（AGPL-3.0-or-later）作为决策 AI；规则引擎只做合法性与边界校验。
- 无 DeepSeek 复盘/顾问、无外部模型调用。
- 独立 Windows 桌面窗口；启动程序必须位于 E 盘，桌面只保留快捷方式。

## 第三方组件与许可

- pjura/mahjong_soul_vision：Apache-2.0。见 `third_party/pjura-mahjong-soul-vision/LICENSE-APACHE-2.0.txt`、`manifest.json`。
- Mortal / libriichi：AGPL-3.0-or-later。见 `third_party/mortal/LICENSE-AGPL-3.0.txt`、`third_party/libriichi/SOURCE-NOTICE.txt`。若对外分发本应用，必须提供对应源码并遵守 AGPL。
- onnxruntime-gpu 1.23.2：MIT；NVIDIA 运行时 DLL 来自 pip 的 nvidia-* 包，受各自许可约束。
- Majan 仅作为研究参考，未复制其应用代码到本仓库；其组件/模型来源和许可见 v1 `refs/vision-advisor` 目录。

## 当前验证状态

- 视觉：`PjuraModel` 在 4 张 fixture 的 54 个牌面 crop 上 54/54；GPU 已可用（CUDAExecutionProvider）。
- 局面：`SnapshotBuilder` 已对 `game-live-first-turn.png`、`game-live-1920-turn.png`、`game-live-1920-chi.png`、`game-live-pon-1364.png`、`game-live-reference-riichi-1920.png`、`game-live-reference-reaction-1920.png`、`game-live-reference-opponent-riichi-1920.png` 等标准模式帧生成符合 `PlayerState.from_snapshot` 的快照；`game-replay2.png`（未到己方回合）按预期拒绝。`game-step-now.png` 的自家吃/碰副露已能检测、拆分并生成 chi/pon 事件（摸牌 1s、暗手 7 张）；该图是“宝牌双刃”活动模式，额外宝牌指示牌不符合标准 1+杠规则，因此暂不作为 Mortal 端到端 fixture。对手的吃/碰副露已可从 1366/1920 标准布局的三块边家副露区检测，测试帧 `game-live-reference-reaction-1920.png` 中的左家三张發碰验证通过。
- 决策：`MortalSnapshotEngine` 已对摸牌、吃、碰、立直、荣和等可行动帧给出合法动作；`game-live-pon-1364.png` 的碰牌来源可唯一推断为庄家（上家）弃出的白板。真实“吃+和”提示帧 `game-live-ron-chi-1920.png` 的荣和牌 6m 可通过手牌/按钮约束与河牌候选消歧，Mortal 选择“荣和”。
- 测试：在 v2 `.venv` 中运行 `pytest -q`，当前 **44 passed**（约 15 秒；HUD 快速路径改造前约 105 秒）。新增真实参考帧 `game-live-reference-call-discard-1920.png` 的回归：`5+20` 风格房间倒计时读成 `4+16` 时只取实时秒数，避免漏判 `call_discard`。新增实时吃牌提示帧 `game-live-chi-live-1920.png` 的回归：单一 `chi` 提示只检查左家河尾高亮，避免右家河尾更亮的高亮环抢占导致 `reaction_candidates` 多候选失败（`test_live_chi_prompt_uses_only_the_left_seat_highlight`）。高亮选择现按按钮语义与暗手推得的候选牌过滤河尾，非候选河尾再亮也不会遮蔽真实鸣牌目标（`tests/test_reaction.py`）。另支持未测量颜色/通用 `prompt` 鸣牌按钮（例如杠）：其候选按吃/碰/杠并集推断，再由 Mortal 合法动作掩码裁决（`test_generic_call_prompt_allows_chi_pon_and_kan_candidates`、`test_generic_call_prompt_uses_engine_legal_actions`），UI 对暗杠/加杠/立直/自摸给出对应提示。新增 `game-live-friendlobby-1920.png` 大厅回归：无宝牌指示牌面板时报告“未识别到对局牌桌”，UI 自动监控显示等待而非红色读取失败；`tests/test_monitor.py` 验证瞬态读取错误会被去抖，连续 3 次失败才显示错误。
- 桌面版本：已实现独立 PySide6 窗口 `src/mahjong_v2/app.py`（自动监控/单帧分析/固定截图分析，展示当前建议、候选项、手牌、牌河、宝牌、场况与校验信息）；`capture.py` 提供 Windows Graphics Capture/Windows.Graphics.DirectX.Direct3D11 抓取窗口客户区（PrintWindow 回退与 WGC 裁剪修正）；`cli.py` 提供 `capture` 与 `analyze`。窗口位置/大小、置顶和透明度（55%–100% 滑块）通过 QSettings 保存恢复，控制按钮带悬停提示。UI 截图模式已用 1920×1080 吃牌 fixture 验证布局与建议卡。真实 1920×1080 友人场 CPU 对局中已验证自动监控：UI 在己方回合显示“打三筒”（10:50:28 余62张、10:51:13 余42张两轮均更新），CPU 回合切换为“等待你的回合…”，WGC 抓取真实游戏窗口客户区正常（证据见 `scratch/desktop-v2-live-1.png`、`scratch/desktop-v2-live-2.png`、`scratch/desktop-v2-live-3.png`）。修复后进一步在真实对局捕获“吃”提示（`scratch/live-reaction-110802.png`、`scratch/live2-reaction-111655.png`）：源码版 v2 UI 正确显示“跳过”响应建议（证据 `scratch/desktop-v2-live-response-verified.png`）。v2 已用 PyInstaller 打包为 `dist\MahjongSoulAssistantV2\MahjongSoulAssistantV2.exe`；打包版单帧截图模式已用实时吃牌 fixture 验证通过，自动监控模式已验证普通对局轮次与 WGC 抓取，并在 11:27 的真实“吃”提示中显示“跳过”响应建议（证据 `scratch/desktop-v2-packaged-live-response.png`）。**最终安装**：`E:\deepseekharness\MahjongSoulAssistantV2\MahjongSoulAssistantV2.exe`；桌面快捷方式 `雀魂助手.lnk` 已指向该安装版（旧 v1 快捷方式备份于 `scratch/雀魂助手-v1-backup.lnk`，旧 v1 安装保留用于回退）。
- 性能：HUD OCR 改为 PP-OCR recognition-only 紧凑字段 crop + 原检测路径回退；冷启动 CLI `analyze` 由 19.26s 降至 **3.77s**（到给出建议），进程内首次 `SnapshotBuilder.read` **1.39s**，暖机后单帧读取 **0.33–0.46s**，Mortal 评估 0.01s。
- 目前已支持：手牌、宝牌、四家牌河、自家吃/碰、吃牌响应、碰牌唯一来源推断、对手吃/碰副露、默认样式立直棒（以红点过滤中心亮边框假阳性）、摸牌判断、行动计时器读取（含 `5+20` 这类奖励秒数格式）、计时器在露牌后无摸牌时的 `call_discard`（自家刚吃/碰后的切牌）阶段、非零供托/本场，以及友人场/宝牌双刃等可见标签下的“四人东/四人南”比赛类型。响应按钮的吃/碰/和牌颜色与 `reach`（立直，按橙色 hue 与红色和牌区分）已区分；`state/offers.py` 用按钮语义（吃/碰/杠/荣和）与暗手约束推导被鸣出的候选牌，再用目标河牌候选/高亮结果消歧；单一 `chi` 提示现在只在左家河尾中选高亮，避免右家河尾更亮的高亮环抢占。真实“吃+和”帧中河牌检测把高亮光晕误识别成河尾 4z 时，仍能由手牌约束确定 6m 并把快照河尾修正为 6m。`tests/fixtures/game-step-now-call-discard.png` 是由 `game-step-now.png` 构造的阶段测试帧（非实战素材）；`tests/fixtures/hud-honba-kyotaku-1364.png` 是 v1 实测截图（含离开提示浮层），仅用于验证顶部 1 供托/3 本场可读；`tests/fixtures/game-live-pon-1364.png`、`tests/fixtures/game-live-ron-chi-1920.png`、`tests/fixtures/game-live-chi-live-1920.png`、`tests/fixtures/game-live-reference-call-discard-1920.png` 是真实响应/切牌提示帧。牌河读取已改为按标准布局 4×6 槽位网格（自家/右/上/左对应 0/270/180/90 旋转）并辅以白色牌面组件精修，解决多行河牌排序、高亮光晕/暗色主题漏牌问题。另对 Majan `recognition-errors` 的 166 张 1920×1080 参考帧复扫，当前 161 帧可生成快照、5 帧失败（自家副露动画 4、未到己方回合 1；结果见 `scratch/userdata_scan_final2.json`），该语料不纳入测试套件。低置信度高亮尾牌按 0/90/180/270 重试并结合按钮/暗手候选校验（`game-live-reference-chi-0010-1920.png`，`test_low_confidence_highlighted_tail_uses_prompt_candidates`）。现已处理大厅/房间等无牌桌画面的误报：没有宝牌指示牌面板时按“未识别到对局牌桌”返回等待；自动监控对瞬态读取错误连续 3 次失败才显示错误，避免鸣牌动画过渡帧闪红。宽度小于 1800 像素的窗口会在识别前按比例放大到 1920 宽，修复 1280×720/1600×900 下的小字号与高亮牌置信度下降（`test_small_capture_is_normalized_to_training_scale`）。仅荣和按钮的响应逻辑已在真实荣和+吃帧上按 `win` 动作裁剪验证（`test_win_only_prompt_resolves_ron_target`）；对局结算等非牌桌画面返回“未识别到对局牌桌”，避免结算时红字报错（`test_result_screen_is_reported_as_no_table`）。
- 尚未实现/尚未实测：四张杠（自家 ankan/kakan/daiminkan）的识别与事件构造、对手副露的完整来源推断（当前对手碰的 target 为占位合法值）、真正的大明杠/四张杠 fixture、自家立直（含非默认立直棒或横置牌，对手白棒红点已支持）、累计状态与回复、真实碰/杠/荣和提示的连续监控验收、打包版自动监控实时响应的长时间验证。对手副露目前仅在参考截图中的左家三张發碰验证过，仍需要真实对局里右家/上家副露、多个副露与重叠牌的 fixture；`game-step-now.png` 说明副露几何存在重叠，后续仍需要更多 1364/1920 标准模式 fixture 验证。
