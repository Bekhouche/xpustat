"""Render the README demo GIF with xpustat's own table code.

    python scripts/make_demo_gif.py                          # sample cluster -> assets/demo.gif
    python scripts/make_demo_gif.py --replay run.ndjson.gz   # frames of a real --record file

The sample mode draws a cluster view of five hosts with simulated values; the
device names and memory sizes are those of the hardware marked tested in the
README. --replay draws the frames a real ``xpustat --record`` wrote instead.

Needs Pillow (not a dependency of xpustat) and a monospace TTF with box-drawing
glyphs; --font picks one (default: Cascadia Mono, then DejaVu Sans Mono).
"""
import argparse
import gzip
import json
import math
import os
import random
import re
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from xpustat import __version__  # noqa: E402
from xpustat import cli  # noqa: E402

cli._USE_COLOR = True  # the renderer emits ANSI codes; this script turns them into pixels

# xterm-like palette on a dark background
BG = (24, 26, 33)
FG = (204, 208, 214)
PALETTE = {
    30: (40, 42, 54), 31: (232, 98, 98), 32: (120, 200, 110), 33: (229, 192, 100),
    34: (97, 160, 234), 35: (198, 120, 221), 36: (86, 182, 194), 37: (204, 208, 214),
    90: (110, 116, 130), 91: (255, 120, 120), 92: (150, 230, 130), 93: (250, 215, 120),
    94: (130, 185, 255), 95: (220, 150, 240), 96: (110, 210, 220), 97: (255, 255, 255),
}
SGR = re.compile(r"\033\[([\d;]*)m")

FONTS = [
    r"C:\Windows\Fonts\CascadiaMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/Library/Fonts/DejaVuSansMono.ttf",
]


def spans(line):
    """Split one ANSI line into (text, color, bold, dim) runs."""
    color, bold, dim, pos = FG, False, False, 0
    for m in SGR.finditer(line):
        if m.start() > pos:
            yield line[pos:m.start()], color, bold, dim
        for code in [int(c) for c in m.group(1).split(";") if c] or [0]:
            if code == 0:
                color, bold, dim = FG, False, False
            elif code == 1:
                bold = True
            elif code == 2:
                dim = True
            elif code in PALETTE:
                color = PALETTE[code]
        pos = m.end()
    if pos < len(line):
        yield line[pos:], color, bold, dim


def draw(frames, path, font_path, size, delay_ms):
    from PIL import Image, ImageDraw, ImageFont

    regular = ImageFont.truetype(font_path, size)
    bold = ImageFont.truetype(font_path, size)
    try:
        bold.set_variation_by_name("Bold")
    except (OSError, ValueError, AttributeError):  # not a variable font: bold falls back to regular
        pass
    cw = regular.getlength("M")
    lh = int(size * 1.45)
    pad = size
    cols = max(len(SGR.sub("", ln)) for fr in frames for ln in fr)
    rows = max(len(fr) for fr in frames)
    w, h = int(cols * cw + 2 * pad), rows * lh + 2 * pad
    images = []
    for fr in frames:
        im = Image.new("RGB", (w, h), BG)
        d = ImageDraw.Draw(im)
        for r, line in enumerate(fr):
            x = pad
            for text, color, b, dim in spans(line):
                if dim:
                    color = tuple(int(c * 0.55 + bg * 0.45) for c, bg in zip(color, BG))
                d.text((x, pad + r * lh), text, font=bold if b else regular, fill=color)
                x += cw * len(text)
        images.append(im.quantize(colors=64, method=Image.Quantize.MEDIANCUT))
    images[0].save(path, save_all=True, append_images=images[1:], duration=delay_ms, loop=0, optimize=True)
    print(f"wrote {path}: {len(images)} frames, {w}x{h}, {os.path.getsize(path) // 1024} KiB")


def view_args(**kw):
    a = dict(show_all=False, show_user=False, show_pid=False, show_cmd=False, show_util=False,
             show_temp=False, show_power=False, show_health=False, show_container=False,
             full_cmd=False, filter=None)
    a.update(kw)
    return SimpleNamespace(**a)


def proc(pid, user, cmd, mem):
    return {"pid": pid, "username": user, "command": cmd, "gpu_mem_mb": mem}


def sample_hosts(t):
    """Five hosts at time step t; one training job ramps up on gpu-node1 and an inference server runs on ascend."""
    rnd = random.Random(t)
    wave = lambda base, amp, ph=0.0: int(max(0, min(100, base + amp * math.sin(t / 2.0 + ph) + rnd.uniform(-3, 3))))
    ramp = min(1.0, t / 6.0)
    train_mem = int(1200 + 17800 * ramp)
    l4 = lambda i, used, util, temp, power, procs: {
        "gpu_index": i, "name": "NVIDIA L4", "mem_used_mb": used, "mem_total_mb": 23034,
        "util_pct": util, "temp_c": temp, "power_w": power, "processes": procs}
    return [
        ("gpu-node1", {"nvidia": [
            l4(0, train_mem + 410, wave(10 + 85 * ramp, 6), int(38 + 31 * ramp), round(16 + 54 * ramp + rnd.uniform(-2, 2), 1),
               [proc(48211, "alice", "python", train_mem)]),
            l4(1, 410, 0, 34, 12.3, []),
        ]}),
        ("rocm-box", {"amd": [
            {"gpu_index": 0, "name": "AMD Radeon RX 7900 XTX", "mem_used_mb": 18420 + rnd.randint(-40, 40),
             "mem_total_mb": 24560, "util_pct": wave(62, 25, 1.0), "temp_c": 71 + rnd.randint(-1, 1),
             "power_w": round(268 + rnd.uniform(-20, 20), 1), "processes": [proc(9132, "bob", "llama-server", 18020)]},
        ]}),
        ("ascend-01", {"huawei": [
            {"npu_id": n, "chip_id": 0, "name": "Ascend 910B2", "mem_used_mb": used, "mem_total_mb": 65536,
             "ai_core_pct": util, "temp_c": temp, "power_w": power,
             "processes": [proc(pid, "infer", "vllm", used - 3100)] if used > 4000 else []}
            for n, used, util, temp, power, pid in [
                (0, 52210, wave(78, 15, 2.0), 52, round(286 + rnd.uniform(-15, 15), 1), 30551),
                (1, 52190, wave(74, 15, 2.6), 51, round(279 + rnd.uniform(-15, 15), 1), 30552),
                (2, 3100, 0, 41, 92.4, 0)]
        ]}),
        ("tt-host", {"tenstorrent": [
            {"tt_device": i, "name": "Blackhole p300c", "mem_used_mb": 0, "mem_total_mb": 0,
             "temp_c": 48 + i + rnd.randint(0, 1), "power_w": round(64 + rnd.uniform(-4, 4), 1), "processes": []}
            for i in range(2)
        ]}),
        ("macbook", {"apple": [
            {"gpu_index": 0, "name": "Apple M5 (10-core GPU)", "mem_used_mb": 6120 + rnd.randint(-60, 60),
             "mem_total_mb": 24576, "util_pct": wave(35, 20, 0.5), "temp_c": 46 + rnd.randint(0, 2),
             "power_w": round(7.5 + rnd.uniform(-1.5, 1.5), 1), "processes": []},
        ]}),
    ]


def cluster_frame(hosts, args, clock, command):
    width = max(len(h) for h, _ in hosts)
    out = [cli._c("32", "$ ") + command, "",
           f"{cli._bold('xpustat')} {__version__}{cli._dim('  ·  ')}{len(hosts)} host(s){cli._dim('  ·  ')}{clock}"]
    for host, devices in hosts:
        out.extend(cli._frame_lines(devices, host, args, width))
    out.append(cli._dim("  refreshing every 1.0s  ·  Ctrl+C to quit"))
    return out


def replay_frames(path, args):
    opener = gzip.open if path.endswith(".gz") else open
    frames = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                fr = json.loads(line)
                head = (f"{cli._bold('xpustat')} {cli._safe(str(fr.get('xpustat_version', '')))}{cli._dim('  ·  ')}"
                        f"{cli._bold(cli._safe(str(fr.get('hostname', ''))))}")
                frames.append([head] + cli._frame_lines(fr.get("devices", fr), "", args))
    return frames


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-o", "--output", default=os.path.join("assets", "demo.gif"))
    p.add_argument("--replay", metavar="FILE", help="render a real `xpustat --record` file instead of the sample")
    p.add_argument("--frames", type=int, default=16, help="sample frames (default 16)")
    p.add_argument("--delay", type=int, default=700, help="ms per frame (default 700)")
    p.add_argument("--font", default=next((f for f in FONTS if os.path.isfile(f)), None))
    p.add_argument("--size", type=int, default=16, help="font size in px (default 16)")
    a = p.parse_args()
    if not a.font:
        p.error("no monospace font found; pass --font /path/to/mono.ttf")
    view = view_args(show_util=True, show_temp=True, show_power=True, show_user=True, show_cmd=True)
    if a.replay:
        frames = replay_frames(a.replay, view)
    else:
        command = "xpustat --ssh gpu-node1,rocm-box,ascend-01,tt-host,macbook -etPuc -i 1"
        frames = [cluster_frame(sample_hosts(t), view, f"Wed Dec 02  14:{20 + t // 60:02d}:{t % 60:02d}  2026", command)
                  for t in range(a.frames)]
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    draw(frames, a.output, a.font, a.size, a.delay)


if __name__ == "__main__":
    main()
