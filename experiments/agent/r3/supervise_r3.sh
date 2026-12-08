#!/bin/bash
# Samantha/Joi R3 自主 agent 巡检循环（GLM，经 /cache/zhangjing/.claude/settings.json）。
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
      timeout 3h claude -p "开工 R3。先读 CLAUDE.md、HENRY.md（最新指令）、../GOAL_R3.md，再读 R2 的 ../REPORT_R2.md、../r2/docs/REPRODUCE_R2.md 和 r2/PROGRESS.md 末尾若干条（只读）。做 S0：写 ../PREREG_R3.md（全部判据、条件与切分，带 date 时间戳）；用 ../r2/code/gen_dialogs_v3.py 换 seed 生成 test_r3（带 gold turn 与 direct/implicit 标签）并先落盘冻结；下载 bge-m3 与 bge-reranker-v2-m3；然后起 val 冒烟（B0/R-gold/R-txt 先行）。产物一律放 ../r3/。长任务放后台；拿不准的写进 ASK.md。更新 PROGRESS.md 再结束本轮。" \
        --permission-mode bypassPermissions > "logs/agent-$ts.log" 2>&1 ;;
    cont)
      timeout 3h claude -c -p "巡检 R3：先读 HENRY.md（最新指令优先）和 REPLY.md（顾问回复，读后在 ASK.md 标已答并执行），再读 PROGRESS.md 和 ../r3/runs/*/status.json。推进卡住的，失败的换方法，跑完的出读数；核实 GPU（只用 0–5）与磁盘规则；离 ../GOAL_R3.md §6 的收敛还差什么就做什么；需要商量的写进 ASK.md，但不要停工。更新 PROGRESS.md 后结束本轮。" \
        --permission-mode bypassPermissions > "logs/agent-$ts.log" 2>&1 ;;
    audit)
      timeout 2h claude -p "你是 Samantha/Joi R3 线的独立验收员，不是执行者，对执行 agent 的说法一律存疑。读 CLAUDE.md、../GOAL_R3.md（重点 §6，按原文逐条）、PROGRESS.md、../REPORT_R3.md、../PREREG_R3.md。逐条核对 §6：文件是否存在；REPORT_R3 里的数字与 ../r3/results/*.json 是否一致（至少抽查 10 个）；PREREG_R3 与 test_r3 的时间戳是否早于对应结果、test_r3 是否只在 H3 读过一次、R3 是否读过 R2 的 test_v3（不允许）；条件 B0/C0/R-txt/R-fact/R-rep/R-gold/R-mm 是否齐全；比较是否配对（同一 test_r3、同一解码、同一评分器）；P3″ 是否两种口径都有图有 json；Qwen3 是否确实 no-thinking。全部通过：写 AUDIT_PASS（含核对记录）。任一不过：删除 DONE，把问题清单追加到 PROGRESS.md 的「验收退回」一节。不要修改任何结果文件。" \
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
