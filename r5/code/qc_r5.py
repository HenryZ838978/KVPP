"""R5 QC：test_r5 唯一允许的剔除（PREREG_R3 §1），剔除记录 r5/data/qc_log_r5.json，不补生成。

规则（与 R2 qc_v3 同口径）：任一轮 user/assistant 为空、回复 <2 字、含 `<think`。
另核对：gold_turn 对齐、mid/update 陈述轮保真（缺关键词的轮生成时已被模板句替换，此处复核）。

用法: qc_r3.py            # 默认扫 r5/data/test_r5_{short,long_s*}.jsonl
"""
import glob, json, time

ROOT = "/cache/zhangjing/samantha"
FILES = sorted(glob.glob(f"{ROOT}/r5/data/test_r5_*.jsonl"))


def main():
    ts = time.strftime("%F %T")
    log, kept, all_rows = [], [], []
    for path in FILES:
        for line in open(path):
            d = json.loads(line)
            bad = None
            for tr in d["turns"]:
                if not tr["user"].strip() or not tr["assistant"].strip() or \
                   len(tr["assistant"]) < 2 or "<think" in tr["assistant"]:
                    bad = "empty/truncated/think turn"
                    break
            # gold_turn 对齐 + 陈述保真
            if not bad:
                for pr in d["probes"]:
                    if pr["gold_turn"] != next(f["turn"] for f in d["facts"] if f["fid"] == pr["fid"]):
                        bad = "gold_turn misaligned"
                        break
            if not bad:
                for fc in d["facts"]:
                    if fc["cls"] in ("mid", "update") and fc.get("key") and \
                       fc["key"] not in d["turns"][fc["turn"]]["user"]:
                        bad = f"statement fidelity: fid {fc['fid']}"
                        break
            if bad:
                log.append(dict(id=d["id"], reason=bad))
            else:
                kept.append(d["id"])
            all_rows.append(d)
    # 分布统计（冻结核对）
    from collections import Counter
    cc, cs = Counter(), Counter()
    np_ = 0
    for d in all_rows:
        for pr in d["probes"]:
            cc[pr["cls"]] += 1
            cs[pr["style"]] += 1
            np_ += 1
    out = dict(created=ts, files=[p.split("/")[-1] for p in FILES], n_total=len(all_rows),
               n_kept=len(kept), removed=log,
               stats=dict(cls=dict(cc), style=dict(cs), implicit_ratio=cs["implicit"] / max(1, np_)),
               long_ratio=sum(1 for d in all_rows if d["kind"] == "long") / max(1, len(all_rows)))
    json.dump(out, open(f"{ROOT}/r5/data/qc_log_r5.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "removed"}, ensure_ascii=False))
    print("removed:", log if log else "none")


if __name__ == "__main__":
    main()
