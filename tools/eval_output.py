#!/usr/bin/env python3
"""
eval_output.py — quantitative check of an ltx_video.py render.

Since I cannot look at pixels here, measure them instead:

  fidelity  PSNR / SSIM-like MSE between the source photo and frame 0
            (the photo is centre-cropped + scaled to the video geometry first,
             which is exactly what LTXVImgToVideoInplace does)
  motion    mean absolute luma difference between frame 0 and the last frame
            (~0 = the model ignored the prompt and froze the image)
  audio     mean / peak level from ffmpeg volumedetect  (silent? clipped?)
  integrity streams, frame count, fps, duration vs. what was requested

    python eval_output.py RENDER.mp4 --source photo.jpg
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from fractions import Fraction


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def probe(path):
    rc, out, err = run(["ffprobe", "-v", "error", "-show_streams", "-show_format",
                        "-of", "json", path])
    if rc:
        sys.exit(f"!! ffprobe failed on {path}: {err[:400]}")
    return json.loads(out)


def ffmpeg(cmd):
    rc, out, err = run(["ffmpeg", "-v", "error", "-y"] + cmd)
    return rc, out, err


def frame(path, n, dest):
    rc, _, err = ffmpeg(["-i", path, "-vf", f"select=eq(n\\,{n})", "-frames:v", "1", dest])
    if rc:
        sys.exit(f"!! could not extract frame {n} from {path}: {err[:400]}")


def psnr(a, b):
    rc, _, err = run(["ffmpeg", "-v", "info", "-i", a, "-i", b,
                      "-lavfi", "[0:v][1:v]psnr", "-f", "null", "-"])
    m = re.search(r"average:([\d.inf]+)", err)
    if not m:
        return {"psnr_avg": None, "raw": err[-300:]}
    mn = re.search(r"min:([\d.inf]+)", err)
    return {"psnr_avg": round(float(m.group(1)), 2),
            "psnr_min": round(float(mn.group(1)), 2) if mn else None}


def ssim(a, b):
    rc, _, err = run(["ffmpeg", "-v", "info", "-i", a, "-i", b,
                      "-lavfi", "[0:v][1:v]ssim", "-f", "null", "-"])
    m = re.search(r"All:([0-9.]+)", err)
    return float(m.group(1)) if m else None


def frame_diff_luma(a, b):
    """Mean absolute difference of luma, 0..255."""
    with tempfile.NamedTemporaryFile(suffix=".pgm") as tf:
        rc, _, err = ffmpeg(["-i", a, "-i", b, "-lavfi",
                             "[0:v][1:v]blend=all_mode=difference,format=gray",
                             "-frames:v", "1", tf.name])
        if rc:
            return None
        data = open(tf.name, "rb").read()
    # PGM P5: header tokens then raw samples
    parts = data.split(b"\n", 3)
    raw = parts[3] if len(parts) == 4 else b""
    if not raw:
        return None
    return sum(raw) / len(raw)


def audio_level(path):
    rc, _, err = run(["ffmpeg", "-v", "info", "-i", path, "-af", "volumedetect",
                      "-f", "null", "-"])
    mean = re.search(r"mean_volume:\s*(-?[\d.]+) dB", err)
    peak = re.search(r"max_volume:\s*(-?[\d.]+) dB", err)
    return {"mean_db": float(mean.group(1)) if mean else None,
            "peak_db": float(peak.group(1)) if peak else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--source", help="the photo that was fed in (for fidelity)")
    ap.add_argument("--expect-frames", type=int)
    ap.add_argument("--expect-size", help="e.g. 1216x512")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    info = probe(args.video)
    v = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    if not v:
        sys.exit(f"!! {args.video} has no video stream")

    frames = int(v.get("nb_frames") or 0)
    fps = Fraction(v.get("avg_frame_rate", "0/1"))
    res = {"file": args.video, "video_codec": v["codec_name"],
           "width": v["width"], "height": v["height"], "frames": frames,
           "fps": float(fps) if fps else None,
           "duration_s": float(info["format"].get("duration", 0)),
           "audio": bool(a), "audio_codec": a["codec_name"] if a else None}

    with tempfile.TemporaryDirectory() as td:
        first, last = f"{td}/first.png", f"{td}/last.png"
        frame(args.video, 0, first)
        frame(args.video, max(frames - 1, 0), last)
        res["motion_mean_abs_luma_diff"] = round(frame_diff_luma(first, last), 3)

        if args.source:
            w, h = v["width"], v["height"]
            ref = f"{td}/ref.png"
            ffmpeg(["-i", args.source, "-vf",
                    f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}",
                    ref])
            res["fidelity_vs_source"] = psnr(first, ref)
            s = ssim(first, ref)
            if s:
                res["fidelity_ssim"] = round(s, 4)

        if a:
            res["audio_level"] = audio_level(args.video)

    checks = []
    if args.expect_frames:
        checks.append(("frame count", frames == args.expect_frames,
                       f"{frames} vs {args.expect_frames}"))
    if args.expect_size:
        want = tuple(int(x) for x in args.expect_size.lower().split("x"))
        got = (v["width"], v["height"])
        checks.append(("size", got == want, f"{got} vs {want}"))
    checks.append(("non-frozen", (res["motion_mean_abs_luma_diff"] or 0) > 1.0,
                   f"diff={res['motion_mean_abs_luma_diff']}"))
    if a:
        lv = res["audio_level"]["mean_db"]
        checks.append(("audio audible", lv is not None and lv > -60.0, f"mean={lv} dB"))
    res["checks"] = [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks]

    if args.json:
        print(json.dumps(res, indent=2))
    else:
        for k, val in res.items():
            if k != "checks":
                print(f"{k:28s} {val}")
        print()
        for c in res["checks"]:
            print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['name']:12s} {c['detail']}")
    return 0 if all(c["ok"] for c in res["checks"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
