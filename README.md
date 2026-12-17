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
- 局面：`SnapshotBuilder` 已对 `game-live-first-turn.png`、`game-live-1920-turn.png`、`game-live-1920-chi.png` 生成符合 `PlayerState.from_snapshot` 的快照；`game-replay2.png`（未到己方回合）按预期拒绝。`game-step-now.png` 的自家吃/碰副露已能检测、拆分并生成 chi/pon 事件（摸牌 1s、暗手 7 张）；该图是“宝牌双刃”活动模式，额外宝牌指示牌不符合标准 1+杠规则，因此暂不作为 Mortal 端到端 fixture。对手的吃/碰副露已可从 1366/1920 标准布局的三块边家副露区检测，测试帧 `game-live-reference-reaction-1920.png` 中的左家三张發碰能让快照生成并由 Mortal 正常评估。
- 决策：`MortalSnapshotEngine` 已对上述 3 个可行动帧给出合法动作（前两张为摸牌打牌；1920-chi 为吃/跳过两种反应）。
- 测试：在 v2 `.venv` 中运行 `pytest -q`，当前 19 passed（约 79 秒）；模型首次 CUDA 初始化耗时计入。
- 目前已支持：手牌、宝牌、四家牌河、自家吃/碰、吃牌响应、摸牌判断、行动计时器读取、计时器在露牌后无摸牌时的 `call_discard`（自家刚吃/碰后的切牌）阶段、非零供托/本场，以及友人场/宝牌双刃等可见标签下的“四人东/四人南”比赛类型。`tests/fixtures/game-step-now-call-discard.png` 是由 `game-step-now.png` 构造的阶段测试帧（非实战素材）；`tests/fixtures/hud-honba-kyotaku-1364.png` 是 v1 实测截图（含离开提示浮层），仅用于验证顶部 1 供托/3 本场可读。
- 尚未实现：四张杠（自家 ankan/kakan/daiminkan）、对手副露的完整来源推断（当前对手碰/杠的 target 为占位合法值，仅用于结构完整的快照）、碰/杠/荣和目标推断、立直（自身/对手）状态、累计状态与回复、实时窗口抓取、UI、打包。对手副露目前仅在参考截图中的左家三张發碰验证过，仍需要真实对局里右家/上家副露、多个副露与重叠牌的 fixture；`game-step-now.png` 说明副露几何存在重叠，后续仍需要更多 1364/1920 标准模式 fixture 验证。HUD 的余牌/场风/计时器/计数依赖 RapidOCR，也需继续扩充 fixture。
