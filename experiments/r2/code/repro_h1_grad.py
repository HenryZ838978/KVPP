import sys, json, random, torch
sys.path.insert(0, "/cache/zhangjing/samantha/r2/code")
import h1_train as H
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch.nn as nn

tok = AutoTokenizer.from_pretrained(H.MP); tok.padding_side = "right"
model = AutoModelForCausalLM.from_pretrained(H.MP, dtype=torch.bfloat16, device_map={"": 3})
H.install_lora(model, 16)
for n, p in model.named_parameters(): p.requires_grad_("lora_" in n)
rng = torch.Generator().manual_seed(20261205)
common = [tok(t, add_special_tokens=False).input_ids[0] for t in ["，","。","的","了","我","你","是","在","有","呢"]]
pick = torch.randint(len(common), (64,), generator=rng)
init = torch.tensor(common, device=model.device)[pick.to(model.device)]
wtok = nn.Parameter(model.get_input_embeddings()(init).clone().float())
ds = H.load_dialogs(["/cache/zhangjing/samantha/r2/data/v3_train.jsonl"])
split = json.load(open("/cache/zhangjing/samantha/r2/data/split_v3.json"))
tc = torch.load("/cache/zhangjing/samantha/r2/runs/h1/teacher_train.pt", map_location="cpu")
tmap = {(x["did"], x["turn"]): x for x in tc}
dialogs = [i for i in split["train"] if i in ds]
order = list(dialogs); random.Random(20261205).shuffle(order)
opt = torch.optim.AdamW([dict(params=[wtok], lr=5e-4),
    dict(params=[m for n, m in model.named_parameters() if "lora_" in n], lr=1e-4)], weight_decay=0.0)
k, step = 8, 0
for di, did in enumerate(order):
    d = ds[did]
    dpts = [t for t in H.sampled_turns(d) if (did, t) in tmap]
    wemb = wtok.to(model.device).to(torch.bfloat16).unsqueeze(0)
    sys_ids = torch.tensor([tok(d["system"], add_special_tokens=True).input_ids], device=model.device)
    mem_k, mem_v = H.write_seg(model, sys_ids, wemb, ckpt=True)
    chunk, nseg = [], 0
    for t in range(len(d["turns"])):
        if t in dpts:
            x = tmap[(did, t)]
            pi = torch.tensor([tok(H.render(tok, H.win_msgs(d, t)), add_special_tokens=False).input_ids], device=model.device)
            ri = torch.tensor([tok(d["turns"][t]["assistant"], add_special_tokens=False).input_ids], device=model.device)
            lo = H.read_kl(model, mem_k, mem_v, pi, ri, x["ids"].to(model.device), x["lp"].to(model.device).float(), ckpt=True)
            chunk.append((t, lo))
        if nseg == k or t == len(d["turns"]) - 1:
            if chunk:
                loss = torch.stack([l for _, l in chunk]).mean()
                print(f"dlg{di} id{did} chunk turns {[tt for tt,_ in chunk]} loss_rg={loss.requires_grad} "
                      f"per_rg={[bool(l.requires_grad) for _,l in chunk]}", flush=True)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step(); step += 1
            mem_k, mem_v = mem_k.detach(), mem_v.detach()
            chunk, nseg = [], 0
            if t == len(d["turns"]) - 1:
                break
        seg = torch.tensor([tok(H.turn_seg_text(tok, d, t), add_special_tokens=False).input_ids], device=model.device)
        mem_k, mem_v = H.write_seg(model, seg, wemb, mem_k, mem_v, ckpt=True)
        nseg += 1
print("NO CRASH in full epoch, steps =", step)
