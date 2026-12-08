# HENRY.md — Henry 的最新指令（最新在最上，优先级高于 CLAUDE.md / GOAL.md）
- **2026-12-05 03:16:56 · Henry：R1 收官，立项 R2「循环记忆槽」，继续推进**
  1. 任务书改为 `../GOAL_R2.md`（覆盖 GOAL.md）。R1（GOAL.md）已验收，产物全部只读，归档在 `agent/r1/`。
  2. 01:04 那条"C6 方案明天讨论、不要动手"已作废：讨论结论就是 GOAL_R2——底座换 Instruct（no-thinking），只用 KV 槽投递，记忆 = 训练出来的循环 gist 槽（Q7 的 B 作为辅臂）。
  3. 节奏：先写 PREREG_R2 + v3 数据 + test_v3 切分落盘，再跑 H0 冒烟。不会就写 ASK.md 找顾问，提问不停工。
  4. 体验第一：不卡、不忘、不漂、边听边想。智能到 Instruct 普通闲聊水平即可。

- **2026-12-05 01:0x · Henry：judge4c 出齐后正常收尾，C6 方案明天讨论**
  1. judge4c 十对出数 → 填 REPORT §4.2 表 → GOAL §4 逐条自查 → 写 `agent/DONE`，照原计划走，不要加新实验。
  2. **C6 槽投递 + 轻量记忆适配（Q7 的 B）明天由 Henry 和顾问讨论后再定，今晚和明天上午都不要动手跑。** Q7/R12 作为立项依据存档即可。
  3. 写 DONE 之前自查：REPORT 每个数字可追到 `results/*.json`；受污染/作废读数（原 test 选型集、G1 泄漏版、修复前 C2）均带标注；变体序列与多重比较风险如实披露；时间戳取自 `date`。
  4. DONE 之后交给 supervise 的验收员，不要自己改结果文件。

- **2026-12-03 · 立项**：按 GOAL.md 开工。重点是体验（不卡、不忘、不漂、边说边想），智能只需对齐到对应 SFT/RL 模型 no-thinking 版本的普通水平。Qwen3-8B（enable_thinking=False）对 Qwen3-8B-Base 这一对必须加入。
