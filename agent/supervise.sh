#!/bin/bash
# Samantha/Joi 自主 agent 巡检循环（GLM，经 /cache/zhangjing/.claude/settings.json）。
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
      timeout 3h claude -p "开工。先读 CLAUDE.md、HENRY.md、../GOAL.md，再看 P1 的产物（../scripts/、../results/summary.txt）。做 R0：核对 P1 数字；搭 samantha conda env 并确定 Mamba2 实现；等 Qwen3-8B-Base / Qwen3-8B 下载完（../logs/dl_q3*.log）后补跑 Qwen3 no-thinking 的 P1；写 ../PREREG.md；开始 P1.5 的数据扩容。长任务放后台；拿不准的写进 ASK.md。建好 PROGRESS.md 再结束本轮。" \
        --permission-mode bypassPermissions > "logs/agent-$ts.log" 2>&1 ;;
    cont)
      timeout 3h claude -c -p "巡检：先读 HENRY.md（最新指令优先）和 REPLY.md（顾问回复，读后在 ASK.md 标已答并执行），再读 PROGRESS.md 和 ../runs/*/status.json。推进卡住的，失败的换方法，跑完的出读数；核实 GPU 与磁盘规则；离 GOAL.md §4 的收敛还差什么就做什么；需要商量的写进 ASK.md，但不要停工。更新 PROGRESS.md 后结束本轮。" \
        --permission-mode bypassPermissions > "logs/agent-$ts.log" 2>&1 ;;
    audit)
      timeout 2h claude -p "你是 Samantha/Joi 线的独立验收员，不是执行者，对执行 agent 的说法一律存疑。读 CLAUDE.md、../GOAL.md（重点 §4）、PROGRESS.md、../REPORT.md、../PREREG.md。逐条核对 §4：文件是否存在；REPORT 里的数字与 results/*.json 是否一致（至少抽查 10 个）；PREREG 的时间戳是否早于对应结果；对照组 C0–C6 是否齐全；比较是否配对（同一 test 集、同一解码）；judge 是否做了正反位置并报了 CI；Qwen3 是否确实是 no-thinking 输出。全部通过：写 AUDIT_PASS（含核对记录）。任一不过：删除 DONE，把问题清单追加到 PROGRESS.md 的「验收退回」一节。不要修改任何结果文件。" \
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
