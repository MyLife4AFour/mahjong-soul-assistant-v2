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
- 决策：`MortalSnapshotEngine` 已对摸牌、吃、碰、立直等可行动帧给出合法动作；`game-live-pon-1364.png` 的碰牌来源可唯一推断为庄家（上家）弃出的白板。
- 测试：在 v2 `.venv` 中运行 `pytest -q`，当前 **23 passed**（约 98 秒）；模型首次 CUDA 初始化耗时计入。
- 目前已支持：手牌、宝牌、四家牌河、自家吃/碰、吃牌响应、碰牌唯一来源推断、对手吃/碰副露、默认样式立直棒（以红点过滤中心亮边框假阳性）、摸牌判断、行动计时器读取、计时器在露牌后无摸牌时的 `call_discard`（自家刚吃/碰后的切牌）阶段、非零供托/本场，以及友人场/宝牌双刃等可见标签下的“四人东/四人南”比赛类型。响应按钮的吃/碰/和牌颜色与 `reach`（立直，按橙色 hue 与红色和牌区分）已区分；只要检测到响应按钮，优先用绿色高亮圈定位被叫出的河牌，吃/碰/杠/荣和共用这一目标推断路径。`tests/fixtures/game-step-now-call-discard.png` 是由 `game-step-now.png` 构造的阶段测试帧（非实战素材）；`tests/fixtures/hud-honba-kyotaku-1364.png` 是 v1 实测截图（含离开提示浮层），仅用于验证顶部 1 供托/3 本场可读；`tests/fixtures/game-live-pon-1364.png` 是真实碰提示帧。
- 尚未实现/尚未实测：四张杠（自家 ankan/kakan/daiminkan）的识别与事件构造、对手副露的完整来源推断（当前对手碰的 target 为占位合法值）、真正的荣和/大明杠 fixture（代码已允许在检测到响应按钮 + 高亮目标时生成 reaction，但暂无真实“和/杠”按钮素材做端到端验证）、自家立直（含非默认立直棒或横置牌，对手白棒红点已支持）、累计状态与回复、实时窗口抓取、UI、打包。对手副露目前仅在参考截图中的左家三张發碰验证过，仍需要真实对局里右家/上家副露、多个副露与重叠牌的 fixture；`game-step-now.png` 说明副露几何存在重叠，后续仍需要更多 1364/1920 标准模式 fixture 验证。HUD 的余牌/场风/计时器/计数依赖 RapidOCR，也需继续扩充 fixture。
