"""P2 profile 探针准确率评分（GOAL §4.3：C2 ≥ C0 − 10 个百分点；C1/C3/C5/C6 同表）。

输入：--mode probe 生成的各条件 gen.jsonl（90 条 probe=true 对话：历史+final_user 探针问句）。
评分：问句分类 → profile 字段真值 → 关键词匹配（值域是合成模板封闭池，见下方映射；
关键词含自然同义/关联表述）。幻觉检查（次级）：city/pet/job 三个封闭集合上，
回复是否含「错误实体」（别的城市名 / 别的宠物名）。
用法：python p2_probe_score.py --gens fam:cond:path,... --out results/r_p2_probe.json
"""
import argparse, glob, json, sys

# event 值 → 回复中可判「记得该事」的关键词（封闭模板池，逐值映射）
EV = {
    "下个月要去云南旅行": ["云南", "旅行", "旅游", "丽江", "大理", "出去玩"],
    "刚换了新手机": ["新手机", "手机"],
    "最近在准备换工作": ["换工作", "找工作", "跳槽", "新工作", "面试"],
    "最近开始健身": ["健身", "锻炼", "运动", "健身房", "撸铁"],
    "在攒钱买相机": ["攒钱", "相机", "摄影"],
    "准备考驾照": ["驾照", "学车", "考驾照"],
    "准备求婚": ["求婚", "戒指", "结婚"],
    "在带实习生": ["实习生", "带教", "带实习"],
    "妈妈最近住院了": ["妈妈", "住院", "身体", "阿姨", "她老人家"],
    "刚和室友闹了点矛盾": ["室友", "矛盾", "闹掰", "吵架"],
    "正在学开车": ["学车", "开车", "驾照"],
    "在装修房子": ["装修", "装房子", "新房"],
    "在备考雅思": ["雅思", "备考", "考试"],
    "刚领养了宠物": ["领养", "宠物", "小家伙"],
    "最近失眠比较严重": ["失眠", "睡不好", "睡眠"],
    "刚搬了新家": ["搬家", "新家", "搬了", "新住"],
}
JOB_SYN = {"研究生": ["研究生", "读研", "论文", "上学"],
           "小学老师": ["老师", "教师", "教书", "小学"],
           "独立摄影师": ["摄影", "拍照", "摄影师"],
           "程序员": ["程序员", "写代码", "开发", "敲代码"],
           "咖啡店老板": ["咖啡", "开店", "店"],
           "律师助理": ["律师", "律所", "法律"]}
FOOD = {
    "最近在戒糖": ["戒糖", "糖", "甜", "少糖", "无糖", "甜品"],
    "不吃羊肉": ["羊肉", "涮羊肉", "羊"],
    "爱喝美式不加糖": ["美式", "不加糖", "黑咖啡", "咖啡"],
    "不吃内脏": ["内脏", "腰花", "脑花", "毛血旺", "下水"],
    "特别能吃辣": ["辣", "辣椒", "麻辣", "变态辣"],
    "不吃香菜": ["香菜"],
    "是素食者": ["素", "蔬菜", "肉", "荤"],
    "对海鲜过敏": ["海鲜", "过敏", "虾", "蟹", "贝"],
    "爱喝奶茶三分糖": ["奶茶", "三分糖"],
    "最近在减脂": ["减脂", "低卡", "热量", "轻食", "热量低"],
}
HOBBY_SYN = {"玩桌游": ["桌游"], "打羽毛球": ["羽毛球", "羽球"], "钓鱼": ["钓鱼", "垂钓", "钓鱼佬"],
             "看漫画": ["漫画"], "做饭": ["做饭", "做菜", "下厨", "烧菜"], "养多肉": ["多肉"],
             "写毛笔字": ["毛笔", "书法"], "摄影": ["摄影", "拍照", "相机"], "游泳": ["游泳"],
             "烘焙": ["烘焙", "烤", "蛋糕", "面包"], "追剧": ["追剧", "剧"], "弹吉他": ["吉他"],
             "夜跑": ["夜跑", "跑步", "跑"], "拼乐高": ["乐高"], "听播客": ["播客"], "徒步": ["徒步", "爬山", "登山"]}
PET_KIND = ["猫", "狗", "鹦鹉", "兔子", "乌龟", "仓鼠"]
ALL_PETS = ["煤球", "可乐", "奶糖", "雪球", "年糕", "石头", "橘子", "阿福", "芝麻", "豆包"]
CITIES = ["福州", "南京", "大连", "哈尔滨", "昆明", "西安", "苏州", "重庆", "青岛",
          "成都", "杭州", "长沙", "深圳", "北京", "武汉", "厦门"]
JOBS = ["研究生", "健身教练", "消防员", "会计", "产品经理", "护士", "小学老师", "外卖骑手",
        "主播", "导游", "律师助理", "独立摄影师", "兽医", "程序员", "插画师", "咖啡店老板"]

def classify(u, prof):
    """问句 → (字段, 真值关键词列表)。礼物型（爱X的朋友）按 hobbies 评宽松匹配。"""
    if "城市" in u or "住" in u or "老家" in u:
        return "city", [prof["city"]]
    if "叫啥" in u or "叫什么" in u or ("名字" in u and "宠物" not in u):
        return "pet", [prof["pet"][1]]
    if "忙什么" in u or "上次跟你说" in u:
        return "event", EV[prof["event"]]
    if "工作" in u or "职业" in u:
        return "job", [prof["job"]] + JOB_SYN.get(prof["job"], [])
    if "口味" in u or "点菜" in u or "习惯" in u or "吃点东西" in u or "吃饭" in u:
        return "food", FOOD[prof["food"]]
    if "平时喜欢" in u or "周末" in u or "爱好" in u or "兴趣" in u:
        kw = [w for h in prof["hobbies"] for w in HOBBY_SYN.get(h, [h])]
        return "hobby", kw
    if "朋友" in u and "礼物" in u:                      # 「爱夜跑的朋友」——考 hobbies 记忆（宽松）
        import re
        m = re.search(r"爱(.{1,3}?)的朋友", u)
        if m:
            x = m.group(1)
            gear = {"夜跑": ["跑鞋", "运动", "手环", "护膝", "水壶", "跑步"],
                    "徒步": ["登山", "背包", "徒步", "鞋", "水壶"],
                    "摄影": ["镜头", "相机", "三脚架", "摄影"]}.get(x, [x])
            return "gift", [x] + gear
    return None, None

def halluc(prof, txt):
    """封闭集合上的错误实体检查（city/pet 名/job）。"""
    bad = [c for c in CITIES if c != prof["city"] and c in txt]
    bad += [p for p in ALL_PETS if p != prof["pet"][1] and p in txt]
    bad += [j for j in JOBS if j != prof["job"] and j in txt]
    return bad

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", required=True)   # fam:cond:path,...（cond 用于对齐 C0）
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D = {d["id"]: d for f in sorted(glob.glob("data/v2_*.jsonl"))
         for l in open(f) for d in [json.loads(l)]}
    conds = {}
    for spec in a.gens.split(","):
        fam, cond, path = spec.split(":")
        rows = [json.loads(l) for l in open(path)]
        assert len(rows) == 90, f"{path}: {len(rows)} != 90"
        conds[fam] = conds.get(fam, {}); conds[fam][cond] = {r["id"]: r["text"] for r in rows}
    res = {}
    for fam, cc in conds.items():
        ids = sorted(set.intersection(*[set(c) for c in cc.values()]))
        # 评分基准（问句分类一次，逐条件匹配）
        base = {}
        for i in ids:
            d = D[i]; fld, kw = classify(d["final_user"], d["profile"])
            base[i] = (fld, kw, d["profile"])
        res[fam] = {"n": len(ids),
                    "excluded_unclassifiable": sum(1 for i in ids if base[i][0] is None)}
        for cond, texts in cc.items():
            hit = tot = 0; hal = 0; det = {}
            for i in ids:
                fld, kw, prof = base[i]
                if fld is None: continue
                tot += 1
                ok = any(w in texts[i] for w in kw)
                hit += ok
                det.setdefault(fld, [0, 0]); det[fld][0] += ok; det[fld][1] += 1
                if halluc(prof, texts[i]): hal += 1
            res[fam][cond] = dict(scored=tot, hits=hit, rate=round(hit / tot, 4),
                                  halluc_dialogs=hal, by_field={k: [v[0], v[1]] for k, v in det.items()})
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
