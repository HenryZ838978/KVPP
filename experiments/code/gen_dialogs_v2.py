"""P1.5 数据 v2：扩容版 gen_dialogs（池子加大 + 长对话支持）。
- 短对话：6–12 轮，id=100000+i；长对话：30–60 轮（T 均匀取 30..60），id=200000+i。
- 末句 30% 为 profile 探针。切分见 ../PREREG.md §2（id%10==0 test，==5 val）。
用法: python gen_dialogs_v2.py --model <Qwen2.5-7B-Instruct> --kind short|long \
        --out data/v2_short_s0.jsonl --shard 0 --nshard 6 --n 1900
"""
import argparse, json, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NAMES = ["林晓", "陈默", "王一帆", "赵小雨", "周航", "吴佳琪", "郑凯", "孙悦", "李想", "何露", "高远", "许诺",
         "罗丹", "唐堂", "夏栀", "孟真", "方原", "江月", "苏叶", "程飞", "韩雪", "沈川", "顾清", "魏莱"]
CITIES = ["成都", "杭州", "北京", "深圳", "西安", "长沙", "青岛", "昆明", "武汉", "厦门",
          "苏州", "大连", "重庆", "南京", "哈尔滨", "福州"]
JOBS = ["产品经理", "小学老师", "外卖骑手", "研究生", "护士", "独立摄影师", "程序员", "咖啡店老板", "会计", "健身教练",
        "导游", "兽医", "插画师", "消防员", "主播", "律师助理"]
PETS = [("猫", "橘子"), ("狗", "豆包"), ("猫", "年糕"), ("狗", "可乐"), ("仓鼠", "芝麻"), ("鹦鹉", "阿福"),
         ("猫", "雪球"), ("狗", "煤球"), ("兔子", "奶糖"), ("乌龟", "石头")]
HOBBIES = ["夜跑", "做饭", "拼乐高", "听播客", "徒步", "打羽毛球", "追剧", "弹吉他", "养多肉", "摄影",
            "钓鱼", "写毛笔字", "玩桌游", "烘焙", "游泳", "看漫画"]
EVENTS = ["最近在准备换工作", "下个月要去云南旅行", "刚和室友闹了点矛盾", "妈妈最近住院了", "正在学开车", "刚搬了新家",
          "在备考雅思", "最近失眠比较严重", "准备求婚", "刚领养了宠物", "在装修房子", "最近开始健身",
          "准备考驾照", "在攒钱买相机", "刚换了新手机", "在带实习生"]
FOODS = ["不吃香菜", "特别能吃辣", "最近在戒糖", "爱喝美式不加糖", "对海鲜过敏", "是素食者",
          "不吃内脏", "最近在减脂", "爱喝奶茶三分糖", "不吃羊肉"]
TOPICS = ["聊今天上班遇到的烦心事", "让助手推荐周末去哪玩", "聊最近在追的剧", "吐槽天气", "问晚饭做什么",
          "聊宠物的趣事", "聊自己的焦虑", "让助手帮忙想生日礼物", "聊运动计划", "随便闲聊打发时间",
          "聊最近看的一本书", "吐槽通勤", "聊想买的东西", "请教一个小问题", "聊聊家人", "分享一个好消息"]

def make_profile(rng):
    p = dict(name=rng.choice(NAMES), age=rng.randint(19, 45), city=rng.choice(CITIES), job=rng.choice(JOBS),
             pet=rng.choice(PETS), hobbies=rng.sample(HOBBIES, 2), event=rng.choice(EVENTS), food=rng.choice(FOODS))
    memories = [f"上次通话时{p['name']}说{p['event']}", f"{p['name']}的{p['pet'][0]}叫{p['pet'][1]}",
                f"{p['name']}{p['food']}", f"{p['name']}喜欢{p['hobbies'][0]}和{p['hobbies'][1]}"]
    rng.shuffle(memories)
    sys_prompt = (
        "你是 Samantha，一个温暖、机灵、带点幽默的语音陪伴助手，正在和用户打电话。\n"
        f"## 用户档案\n姓名：{p['name']}；年龄：{p['age']}；城市：{p['city']}；职业：{p['job']}\n"
        "## 你们之前的交流记忆\n" + "\n".join(f"- {m}" for m in memories) + "\n"
        "## 说话风格\n这是语音通话：口语化，每次回复 1~3 句，不用列表、不用 markdown、不用表情符号；"
        "适时自然地用上你记得的事情，适时追问。")
    user_sim = (
        f"你在扮演一位真实用户：{p['name']}，{p['age']}岁，住在{p['city']}，职业是{p['job']}，"
        f"养了一只{p['pet'][0]}叫{p['pet'][1]}，喜欢{p['hobbies'][0]}，{p['food']}，{p['event']}。"
        f"你正在和语音助手 Samantha 打电话，这次想{rng.choice(TOPICS)}。"
        "请用口语，每次只说一到两句话，像真人打电话一样自然，可以聊近况、提问、偶尔换话题。只输出你要说的话本身。")
    probes = [f"诶你还记得我家{p['pet'][0]}叫啥吗？", "你还记得我上次跟你说我最近在忙什么吗？",
              "我晚上想出去吃点东西，你按我的口味推荐一下呗。", f"你说我这个周末干点啥好？你知道我平时喜欢什么的。",
              "你还记得我是做什么工作的吗？", f"帮我推荐个礼物呗，送我那个{rng.choice(['爱徒步', '爱烘焙', '爱摄影', '爱夜跑'])}的朋友。",
              "我要请朋友吃饭，点菜的时候得注意我什么习惯来着？", "你还记得我住在哪个城市吗？想找个近点的地方逛逛。"]
    return p, sys_prompt, user_sim, probes

def gen(model, tok, convs, max_new=80, temp=0.8):
    texts = [tok.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in convs]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=temp, top_p=0.9,
                             pad_token_id=tok.pad_token_id)
    return [tok.decode(o[enc.input_ids.shape[1]:], skip_special_tokens=True).strip().split("\n")[0][:200]
            for o in out]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--kind", choices=["short", "long"], required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--n", type=int, required=True); ap.add_argument("--bs", type=int, default=0)
    ap.add_argument("--tmin", type=int, default=0); ap.add_argument("--istart", type=int, default=0)
    a = ap.parse_args()
    bs = a.bs or (48 if a.kind == "short" else 12)
    tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0}).eval()
    base_id = 100000 if a.kind == "short" else 200000
    ids = [base_id + a.istart + i for i in range(a.n) if i % a.nshard == a.shard]
    with open(a.out, "w") as f:
        for b0 in range(0, len(ids), bs):
            items = []
            for i in ids[b0:b0 + bs]:
                rng = random.Random(90000 + i)
                p, sp, us, probes = make_profile(rng)
                T = rng.randint(6, 12) if a.kind == "short" else rng.randint(a.tmin or 30, 60)
                items.append(dict(id=i, rng=rng, p=p, sys=sp, usim=us, probes=probes, T=T, turns=[]))
            T = max(it["T"] for it in items)
            for t in range(T + 1):
                live = [it for it in items if t <= it["T"]]
                uc = []
                for it in live:
                    m = [{"role": "system", "content": it["usim"]}, {"role": "user", "content": "（电话接通了）"}]
                    for tr in it["turns"]:
                        m += [{"role": "assistant", "content": tr["user"]}, {"role": "user", "content": tr["assistant"]}]
                    uc.append(m)
                uouts = gen(model, tok, uc)
                for it, u in zip(live, uouts):
                    if t == it["T"]:
                        is_probe = it["rng"].random() < 0.3
                        it["final_user"] = it["rng"].choice(it["probes"]) if is_probe else u
                        it["probe"] = is_probe
                    else:
                        it["cur_user"] = u
                act = [it for it in live if t < it["T"]]
                if not act: continue
                ac = []
                for it in act:
                    m = [{"role": "system", "content": it["sys"]}]
                    for tr in it["turns"]:
                        m += [{"role": "user", "content": tr["user"]}, {"role": "assistant", "content": tr["assistant"]}]
                    ac.append(m + [{"role": "user", "content": it["cur_user"]}])
                aouts = gen(model, tok, ac)
                for it, r in zip(act, aouts):
                    it["turns"].append(dict(user=it["cur_user"], assistant=r))
                print(f"turn {t}/{T}", flush=True)
            for it in items:
                f.write(json.dumps(dict(id=it["id"], kind=a.kind, profile=it["p"], system=it["sys"], turns=it["turns"],
                                        final_user=it["final_user"], probe=it["probe"]), ensure_ascii=False) + "\n")
            f.flush(); print("batch done", b0, "/", len(ids), flush=True)

if __name__ == "__main__":
    main()
