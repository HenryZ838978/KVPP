#!/usr/bin/env bash
# KVPP showcase —— 无头逐帧渲染 + 合成视频（X 推文物料）
#
# 用法：  bash render_video.sh [输出文件]
# 依赖：  Google Chrome（headless）、ffmpeg、python3
# 产物：  out/kvpp_showcase.mp4  （1600x1000 @30fps，30 秒，带配乐）
#
# 原理：页面以 ?render=1 进入帧驱动模式，window.__renderSeek(p) 按进度出确定性帧；
#       本脚本逐帧 seek→截图，再交给 ffmpeg 合成。不依赖实时动画，可无人值守跑。
set -euo pipefail
cd "$(dirname "$0")"

OUT="${1:-out/kvpp_showcase.mp4}"
FPS=30
SECS=30
W=1600
H=1000
PORT=8799
BGM="assets/kvpp_bgm_30s.m4a"
FRAMES=$((FPS * SECS))
TMP="$(mktemp -d)/frames"
mkdir -p "$TMP" "$(dirname "$OUT")"

CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
[ -x "$CHROME" ] || CHROME="$(command -v google-chrome || command -v chromium || true)"
[ -n "$CHROME" ] || { echo "找不到 Chrome"; exit 1; }

echo "[1/4] 起本地服务 :$PORT"
python3 -m http.server "$PORT" --directory .. >/dev/null 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
sleep 1.2

echo "[2/4] 逐帧渲染 $FRAMES 帧（${W}x${H} @${FPS}fps）"
python3 - "$CHROME" "$PORT" "$TMP" "$FRAMES" "$W" "$H" <<'PY'
import asyncio, base64, json, subprocess, sys, time, urllib.request, shutil, os
chrome, port, outdir, frames, W, H = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6]

# 启动 headless Chrome + DevTools
prof = outdir + "/_prof"
proc = subprocess.Popen([chrome, "--headless=new", "--remote-debugging-port=9333",
    f"--window-size={W},{H}", "--hide-scrollbars", "--force-device-scale-factor=1",
    "--disable-gpu", "--no-first-run", f"--user-data-dir={prof}",
    f"http://localhost:{port}/showcase/index.html?render=1"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def ws_url():
    for _ in range(60):
        try:
            d = json.load(urllib.request.urlopen("http://localhost:9333/json"))
            for t in d:
                if t.get("type") == "page" and "showcase" in t.get("url", ""):
                    return t["webSocketDebuggerUrl"]
        except Exception:
            pass
        time.sleep(0.4)
    raise SystemExit("Chrome DevTools 未就绪")

try:
    import websockets
except ImportError:
    proc.kill(); raise SystemExit("缺 websockets：pip3 install websockets")

async def main():
    url = ws_url()
    async with websockets.connect(url, max_size=64*1024*1024) as ws:
        i = [0]
        async def cmd(method, params=None):
            i[0] += 1
            await ws.send(json.dumps({"id": i[0], "method": method, "params": params or {}}))
            while True:
                m = json.loads(await ws.recv())
                if m.get("id") == i[0]:
                    return m.get("result", {})
        # 等页面与字体就绪
        for _ in range(50):
            r = await cmd("Runtime.evaluate", {"expression": "!!window.__renderReady", "returnByValue": True})
            if r.get("result", {}).get("value"):
                break
            await asyncio.sleep(0.3)
        await cmd("Runtime.evaluate", {"expression": "document.fonts.ready.then(()=>1)", "awaitPromise": True, "returnByValue": True})
        await asyncio.sleep(0.8)

        for f in range(frames):
            p = f / (frames - 1)
            await cmd("Runtime.evaluate", {"expression": f"window.__renderSeek({p})", "returnByValue": True})
            shot = await cmd("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
            with open(f"{outdir}/f{f:05d}.png", "wb") as fh:
                fh.write(base64.b64decode(shot["data"]))
            if f % 30 == 0:
                print(f"    {f}/{frames}", flush=True)
asyncio.run(main())
proc.kill()
shutil.rmtree(prof, ignore_errors=True)
PY

echo "[3/4] 合成视频"
if [ -f "$BGM" ]; then
  ffmpeg -y -v error -framerate "$FPS" -i "$TMP/f%05d.png" -i "$BGM" \
    -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:white" \
    -c:v libx264 -pix_fmt yuv420p -crf 18 -preset slow \
    -c:a aac -b:a 192k -shortest -movflags +faststart "$OUT"
else
  echo "    （未找到 $BGM，输出无声版）"
  ffmpeg -y -v error -framerate "$FPS" -i "$TMP/f%05d.png" \
    -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:white" \
    -c:v libx264 -pix_fmt yuv420p -crf 18 -preset slow -movflags +faststart "$OUT"
fi

echo "[4/4] 完成：$OUT"
ffprobe -v error -show_entries format=duration,size -show_entries stream=codec_name,width,height -of default=nw=1 "$OUT"
echo "    帧目录：$TMP（如需重新合成可直接复用）"
