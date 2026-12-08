#!/bin/bash
# Samantha/Joi R4 自主 agent 巡检循环（GLM，经 /cache/zhangjing/.claude/settings.json）。
# 首轮开工；之后每 INTERVAL 秒 claude -c 续同一会话巡检。
# 出现 DONE → 另起全新会话做对抗式验收：通过写 AUDIT_PASS 并停；不通过删 DONE 继续。
# 停：touch /cache/zhangjing/samantha/agent/STOP
export PATH=/cache/zhangjing/.local/node22/bin:$PATH
export HOME=/cache/zhangjing HF_HOME=/cache/zhangjing/.cache/huggingface IS_SANDBOX=1 PYTHONNOUSERSITE=1
cd /cache/zhangjing/samantha/agent || exit 1
mkdir -p logs
INTERVAL=${INTERVAL:-1800}
log() { echo "$(date '+%F %T') $*" >> logs/supervise.log; }

run() {  # $1 = new | cont | audit
  local ts; ts=$(date +%m%d-%H%M)
  case "$1" in
    new)
      timeout 3h claude -c -p "开工 R4（R3 已验收收敛，见 r3/AUDIT_PASS）。先读 HENRY.md（最新指令）、CLAUDE.md、../GOAL_R4.md。R4 是工程决策不是新机制：R3 已把缺口钉死在检索覆盖 recall@k 0.258，读出与时延不是瓶颈。做 S0：写 ../PREREG_R4.md（条件、判据、阈值、切分，带 date 时间戳）；用 ../r3/code/gen_dialogs_r3.py 换 seed 生成 val_r4 与 test_r4（同一分布切，规格对齐 test_r3，带 gold turn 与 direct/implicit 标签），test_r4 落盘记 md5 后冻结；下载 GOAL_R4 §3 的更强 reranker；然后起 A1 的 k 扫档（k2 复现 / k5 / k10，val_r4，每档报 recall@k 与 profile 双基准）。产物一律放 ../r4/。test_r3 与 test_v3 禁读。长任务放后台；拿不准的写进 ASK.md。更新 PROGRESS.md 再结束本轮。" \
        --permission-mode bypassPermissions > "logs/agent-$ts.log" 2>&1 ;;
    cont)
      timeout 3h claude -c -p "巡检 R4：先读 HENRY.md（最新指令优先）和 REPLY.md（顾问回复，读后在 ASK.md 标已答并执行），再读 PROGRESS.md 和 ../r4/runs/*/status.json。推进卡住的，失败的换方法，跑完的出读数；核实 GPU（只用 0–5）与磁盘规则；离 ../GOAL_R4.md §7 的收敛还差什么就做什么；需要商量的写进 ASK.md，但不要停工。更新 PROGRESS.md 后结束本轮。" \
        --permission-mode bypassPermissions > "logs/agent-$ts.log" 2>&1 ;;
    audit)
      timeout 2h claude -p "你是 Samantha/Joi R4 线的独立验收员，不是执行者，对执行 agent 的说法一律存疑。读 CLAUDE.md、../GOAL_R4.md（重点 §7，按原文逐条）、PROGRESS.md、../REPORT_R4.md、../PREREG_R4.md。逐条核对 §7：文件是否存在；REPORT_R4 里的数字与 ../r4/results/*.json 是否一致（至少抽查 10 个）；PREREG_R4 与 test_r4 的时间戳（+md5）是否早于对应结果、test_r4 是否只在 H4 读过一次、R4 是否读过 test_r3 或 test_v3（均不允许，grep 核）；条件 B0/C0/R-goldC/最佳条件/R-mm 是否齐全、A1–A4 的 val_r4 消融是否齐；profile 判据基准由 B0 改为 C0 是否在 REPORT 显著声明且双基准并排；选型集与 test_r4 同分布是否给出 cls×style 占比证据；主判据与护栏是否附配对差 95% CI；比较是否配对（同一 test_r4、同一解码、同一评分器）；P4 是否 partial 与 critpath 两口径都有图有 json 且组件耗时分项齐；Qwen3 是否确实 no-thinking。全部通过：写 AUDIT_PASS（含核对记录）。任一不过：删除 DONE，把问题清单追加到 PROGRESS.md 的「验收退回」一节。不要修改任何结果文件。" \
        --permission-mode bypassPermissions > "logs/audit-$ts.log" 2>&1 ;;
  esac
  log "round $1 done rc=$?"
}

[ -f STOP ] && rm -f STOP
if [ -f .started ]; then run cont; else touch .started; run new; fi
while [ ! -f STOP ] && [ ! -f AUDIT_PASS ]; do
  if [ -f DONE ]; then
    run audit
    [ -f AUDIT_PASS ] && break
    [ -f DONE ] && { log "audit left DONE without AUDIT_PASS; removing DONE"; rm -f DONE; }
    run cont
    continue
  fi
  sleep "$INTERVAL"
  [ -f STOP ] && break
  run cont
done
[ -f AUDIT_PASS ] && log "CONVERGED: audit passed" || log "supervise stopped"
