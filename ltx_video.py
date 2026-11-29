#!/usr/bin/env python3
"""
ltx_video.py — image + prompt + duration -> video, using LTX-2.5 on a local ComfyUI.

Talks to a running ComfyUI server over its HTTP API (no browser needed):

    1. uploads the photo          POST /upload/image
    2. builds an API workflow     (native comfy-core LTXV nodes)
    3. queues it                  POST /prompt
    4. waits for the render       GET /history/<id>
    5. downloads the mp4          GET /view

Minimal:
    python ltx_video.py -i photo.jpg -p "slow push-in, dust drifting in the light" -d 5

Typical:
    python ltx_video.py -i photo.jpg -p "..." -d 8 --megapixels 0.9 \\
        --enhance --audio --output cafe.mp4 --json

Sample:  input/barcelona.jpg ships with this repo, so the quick start below is
self-contained.

Presets (--preset): draft | standard | quality   (see PRESETS below)

Requires: a ComfyUI >= 0.39 with LTX-2.5 weights, and `requests` (already in
the project venv).  Default model names match this install:
    diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors
    text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors
    vae/ltx-2.5-video-vae-bf16.safetensors + vae/ltx-2.5-audio-vae-bf16.safetensors
    latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import uuid
from typing import Any

try:
    import requests
except ImportError:  # pragma: no cover
    sys.exit("needs `requests`:  pip install requests")

# --------------------------------------------------------------------------
# defaults for this machine
# --------------------------------------------------------------------------
DEFAULTS = {
    "host": "http://127.0.0.1:8188",
    "unet": "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
    "clip": "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
    "enhance_clip": "gemma4_e2b_it_bf16.safetensors",
    "video_vae": "ltx-2.5-video-vae-bf16.safetensors",
    "audio_vae": "ltx-2.5-audio-vae-bf16.safetensors",
    "upscaler": "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
    "negative": "pc game, console game, video game, cartoon, childish, ugly",
}

# sigma schedules for the *distilled* LTX-2.5 transformer (few-step path).
# N steps -> N+1 sigmas; the tail values are what actually shape the detail.
SIGMAS = {
    8: "1.0, 0.99375, 0.9875, 0.975, 0.909375, 0.725, 0.421875, 0.0",
    6: "1.0, 0.9875, 0.975, 0.909375, 0.725, 0.421875, 0.0",
    4: "1.0, 0.975, 0.909375, 0.725, 0.421875, 0.0",
}
# second (refine) pass: short high-sigma-only schedule, one entry per model
# evaluation plus the terminating 0.0.  --refine-steps truncates it.
REFINE_SIGMA_STEPS = ("0.85", "0.7250", "0.4219")


def refine_sigmas(steps: int) -> str:
    """Refine-pass sigma schedule for `steps` model evaluations (1-3).

    Truncates from the *low-noise* end: with fewer evaluations the coarse
    correction of the upscaled latent still happens, only the final fine-detail
    polish is skipped.  steps=3 reproduces the original schedule byte for byte.
    """
    n = max(1, min(int(steps), len(REFINE_SIGMA_STEPS)))
    return ", ".join(REFINE_SIGMA_STEPS[:n]) + ", 0.0"

PRESETS = {
    #                     final MP  steps  refine2x  enhance  audio
    "draft":     dict(megapixels=0.40, steps=8, upscale=False, enhance=False, audio=False),
    "standard":  dict(megapixels=0.65, steps=8, upscale=True,  enhance=False, audio=True),
    "quality":   dict(megapixels=0.90, steps=8, upscale=True,  enhance=True,  audio=True),
}

TILE_SIZE, TILE_OVERLAP = 768, 64
TEMPORAL_SIZE, TEMPORAL_OVERLAP = 4096, 32


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def snap(n: float, multiple: int) -> int:
    """Round to the nearest multiple (>= multiple)."""
    return max(multiple, int(round(n / multiple)) * multiple)


def frame_count(duration: float, fps: float) -> int:
    """LTX's video VAE is 8x temporal with a 1-frame keyframe -> 8n+1."""
    n = max(1, round(duration * fps))
    return 8 * max(1, round((n - 1) / 8)) + 1


def fit_dims(src_w: int, src_h: int, megapixels: float, multiple: int) -> tuple[int, int]:
    """Target pixel size for the `src` aspect ratio at ~megapixels, snapped to
    `multiple`. Rounding both axes independently skews the aspect ratio (which the
    model then centre-crops away), so probe the 3x3 neighbourhood and keep
    whichever pair matches the source aspect best."""
    ar = src_w / src_h
    w0 = math.sqrt(megapixels * 1e6 * ar)
    h0 = w0 / ar
    base_w, base_h = int(round(w0 / multiple)), int(round(h0 / multiple))
    best, best_err = (multiple, multiple), None
    for dw in (-1, 0, 1):
        for dh in (-1, 0, 1):
            W = max(multiple, (base_w + dw) * multiple)
            H = max(multiple, (base_h + dh) * multiple)
            err = (abs(math.log((W / H) / ar)) * 100.0          # aspect error dominates
                   + abs(math.log((W * H) / (megapixels * 1e6))) * 8.0)
            if best_err is None or err < best_err:
                best, best_err = (W, H), err
    return best


def combo_options(spec: Any) -> list[str]:
    """Choice list from an /object_info input spec.

    ComfyUI has shipped this a few ways: the old ``[["a", "b"], {...}]``, and
    (>= 0.46) ``["COMBO", {"options": [...]}]``.  Handle both without crashing."""
    if isinstance(spec, (list, tuple)) and spec:
        if isinstance(spec[0], (list, tuple)):            # old: [[names], {cfg}]
            return list(spec[0])
        if len(spec) > 1 and isinstance(spec[1], dict):   # new: ["COMBO", {"options": [names]}]
            opts = spec[1].get("options")
            if isinstance(opts, (list, tuple)):
                return list(opts)
        return []
    if isinstance(spec, dict):
        opts = spec.get("options")
        return list(opts) if isinstance(opts, (list, tuple)) else list(spec.values())
    return []


def src_size(path: str) -> tuple[int, int]:
    """Read the photo's pixel size without pulling in numpy/torch."""
    try:
        from PIL import Image  # in the venv
        with Image.open(path) as im:
            return im.size
    except Exception:
        return 1920, 1080  # sane fallback; LTXVImgToVideoInplace re-crops anyway


class ComfyUI:
    """Tiny ComfyUI HTTP client (upload / queue / wait / fetch)."""

    def __init__(self, host: str, timeout: float = 60.0, verbose: bool = True):
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.verbose = verbose
        self.client_id = str(uuid.uuid4())
        self.render_timeout = 3600.0
        self.s = requests.Session()

    def ping(self) -> dict:
        try:
            r = self.s.get(f"{self.host}/system_stats", timeout=10)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            raise SystemExit(
                f"!! ComfyUI not reachable at {self.host}\n"
                f"   start it first, e.g.:  bash start_comfyui.sh\n   ({e})"
            )

    def upload(self, path: str) -> str:
        if not os.path.isfile(path):
            raise SystemExit(f"!! image not found: {path}")
        with open(path, "rb") as fh:
            r = self.s.post(
                f"{self.host}/upload/image",
                files={"image": (os.path.basename(path), fh)},
                data={"type": "input", "overwrite": "true"},
                timeout=self.timeout,
            )
        r.raise_for_status()
        name = r.json()["name"]
        self._log(f"uploaded {os.path.basename(path)} -> input/{name}")
        return name

    def submit(self, graph: dict) -> str:
        payload = {"prompt": graph, "client_id": self.client_id}
        r = self.s.post(f"{self.host}/prompt", json=payload, timeout=self.timeout)
        if r.status_code != 200:
            try:
                err = r.json()
            except ValueError:
                r.raise_for_status()
            raise SystemExit("!! workflow rejected by ComfyUI:\n"
                             + json.dumps(err, indent=2)[:4000])
        pid = r.json()["prompt_id"]
        self._log(f"queued prompt {pid}")
        return pid

    # ---- websocket runner: real progress + per-node timings ---------------
    async def _run_ws(self, graph: dict, timeout: float):
        import asyncio
        import aiohttp

        ws_url = self.host.replace("http://", "ws://").replace("https://", "wss://")
        node_times: dict[str, float] = {}
        node_order: list[str] = []
        t0 = time.time()

        timeout = aiohttp.ClientTimeout(total=None, sock_connect=20)
        async with aiohttp.ClientSession(timeout=timeout) as s:
            async with s.ws_connect(f"{ws_url}/ws?clientId={self.client_id}") as ws:
                async with s.post(f"{self.host}/prompt", json={
                        "prompt": graph, "client_id": self.client_id}) as resp:
                    if resp.status != 200:
                        body = await resp.text()
                        raise SystemExit(f"!! workflow rejected by ComfyUI ({resp.status}):\n{body[:4000]}")
                    pid = (await resp.json())["prompt_id"]
                    self.last_prompt_id = pid
                    self._log(f"queued prompt {pid}")

                last_prog = last_beat = last_check = 0.0
                while True:
                    el = time.time() - t0
                    if el > self.render_timeout:
                        raise SystemExit(f"!! timed out after {self.render_timeout:.0f}s (prompt {pid})")
                    try:
                        # 20s slice: ComfyUI is silent for long stretches while it
                        # encodes text / decodes latents, so never treat silence as death
                        msg = await asyncio.wait_for(ws.receive(), timeout=20)
                    except asyncio.TimeoutError:
                        el = time.time() - t0
                        if el - last_beat >= 15.0:
                            last_beat = el
                            self._log(f"  ... {el:6.1f}s  working (no step progress yet)")
                        if el - last_check >= 30.0:              # safety net: did it finish anyway?
                            last_check = el
                            async with s.get(f"{self.host}/history/{pid}") as hr:
                                hist = (await hr.json()).get(pid)
                            if hist:
                                return pid, hist, node_order, node_times
                        continue
                    except aiohttp.ClientError as e:
                        self._log(f"   ws dropped ({e.__class__.__name__}), polling instead")
                        return pid, None, node_order, node_times
                    if msg.type == aiohttp.WSMsgType.CLOSED:
                        self._log("   ws closed, polling instead")
                        return pid, None, node_order, node_times
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        continue
                    ev = json.loads(msg.data)
                    typ, data = ev.get("type"), ev.get("data", {}) or {}
                    if data.get("prompt_id") not in (None, pid):
                        continue
                    el = time.time() - t0

                    if typ == "executing":
                        nid = data.get("node")
                        if nid is None:                          # execution finished
                            continue
                        key = str(nid)
                        if key not in node_times:
                            node_times[key] = el
                            node_order.append(key)
                    elif typ == "progress":
                        v, m = data.get("value") or 0, data.get("max") or 1
                        prog_pct = 100.0 * v / m
                        if el - last_prog >= 5.0:
                            last_prog = el
                            self._log(f"  ... {el:6.1f}s  {prog_pct:5.1f}% "
                                      f"(step {int(v)}/{int(m)})")
                    elif typ == "execution_cached":
                        for nid in data.get("nodes", []):
                            node_times.setdefault(str(nid), 0.0)
                            if str(nid) not in node_order:
                                node_order.append(str(nid))
                    elif typ in ("execution_success", "execution_error"):
                        if typ == "execution_error":
                            raise SystemExit("!! ComfyUI reported an error:\n"
                                             + json.dumps(data, indent=2)[:4000])
                        # give the server a beat to persist history
                        await asyncio.sleep(1.5)
                        async with s.get(f"{self.host}/history/{pid}") as hr:
                            hist = (await hr.json()).get(pid)
                        return pid, hist, node_order, node_times

    def run_ws(self, graph: dict, timeout: float):
        """Returns (pid, history|None, node_order, node_times). history is None if
        the socket dropped - the caller then polls `pid` (already queued!)."""
        import asyncio
        self.render_timeout = timeout
        self.last_prompt_id = None
        try:
            return asyncio.run(self._run_ws(graph, timeout))
        except SystemExit:
            raise
        except Exception as e:                                   # noqa: BLE001
            print(f"   websocket progress unavailable ({e.__class__.__name__}: {e}); "
                  f"polling instead", file=sys.stderr)
            return self.last_prompt_id, None, [], {}, []

    # ---- polling fallback --------------------------------------------------
    def wait(self, pid: str, timeout: float = 3600.0, heartbeat: float = 15.0) -> dict:
        t0 = time.time()
        last_beat = 0.0
        while True:
            el = time.time() - t0
            if el > timeout:
                raise SystemExit(f"!! timed out after {timeout:.0f}s (prompt {pid})")
            try:
                h = self.s.get(f"{self.host}/history/{pid}", timeout=30).json()
            except requests.RequestException:
                h = {}
            if pid in h:
                entry = h[pid]
                status = entry.get("status", {})
                if status.get("status_str") == "error" or status.get("completed") is False:
                    raise SystemExit("!! ComfyUI reported an error:\n"
                                     + json.dumps(status, indent=2)[:4000])
                return entry
            if el - last_beat >= heartbeat:
                last_beat = el
                try:
                    q = self.s.get(f"{self.host}/queue", timeout=15).json()
                    pos = len(q.get("queue_pending", []))
                except requests.RequestException:
                    pos = 0
                self._log(f"  ... rendering, {el:6.1f}s elapsed "
                          f"({pos} job(s) ahead in the queue)")
            time.sleep(2.0)

    def fetch_output(self, history: dict, dest: str | None) -> tuple[str, bytes]:
        """Return (name, bytes) of the first video/image the run produced."""
        for node_id, out in history.get("outputs", {}).items():
            for item in out.get("images", []) + out.get("gifs", []):
                params = {"filename": item["filename"],
                          "subfolder": item.get("subfolder", ""),
                          "type": item.get("type", "output")}
                r = self.s.get(f"{self.host}/view", params=params, timeout=300)
                r.raise_for_status()
                name = dest or os.path.basename(item["filename"])
                if dest and not os.path.splitext(dest)[1]:
                    name = dest + "." + (item["filename"].rsplit(".", 1)[-1] or "mp4")
                os.makedirs(os.path.dirname(os.path.abspath(name)) or ".", exist_ok=True)
                with open(name, "wb") as fh:
                    fh.write(r.content)
                return name, r.content
        raise SystemExit("!! run finished but produced no output:\n"
                         + json.dumps(history.get("outputs", {}), indent=2)[:2000])

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# graph builder
# --------------------------------------------------------------------------
def build_graph(
    image: str,
    prompt: str,
    negative: str,
    frames: int,
    fps: float,
    width: int,
    height: int,
    args,
) -> dict[str, dict[str, Any]]:
    """
    Natively-supported comfy-core LTXV pipeline:

      LoadImage -> LTXVPreprocess -> [optional Gemma prompt enhancer]
                -> CLIPTextEncode (+negative) -> LTXVConditioning
      EmptyLTXVLatentVideo(half res if --upscale) + LTXVEmptyLatentAudio
                -> LTXVImgToVideoInplace(first frame) -> LTXVConcatAVLatent
                -> SamplerCustomAdvanced(distilled sigmas)
                -> [optional LTXVLatentUpsampler x2 + 2nd short pass]
                -> LTXVSeparateAVLatent -> VAEDecodeTiled + LTXVAudioVAEDecode
                -> CreateVideo -> SaveVideo
    """
    g: dict[str, dict[str, Any]] = {}

    def node(cls: str, inputs: dict, title: str = "") -> str:
        nid = str(len(g) + 1)
        g[nid] = {"class_type": cls, "inputs": inputs}
        if title:
            g[nid]["_meta"] = {"title": title}
        return nid

    refine = bool(args.upscale)
    base_w = width // 2 if refine else width
    base_h = height // 2 if refine else height
    # EmptyLTXVLatentVideo works in pixel space and divides by 32 itself
    base_w, base_h = snap(base_w, 32), snap(base_h, 32)

    seed = args.seed if args.seed is not None and args.seed >= 0 else random.randint(0, 2**53)

    # --- inputs / models ---------------------------------------------------
    n_img = node("LoadImage", {"image": image}, "Input photo")
    n_pre = node("LTXVPreprocess", {"image": [n_img, 0],
                                   "img_compression": args.img_compression},
                 "Preprocess first frame")
    n_unet = node("UNETLoader", {"unet_name": args.unet, "weight_dtype": "default"}, "LTX-2.5 transformer")
    n_clip = node("CLIPLoader", {"clip_name": args.clip, "type": "ltxv", "device": "default"}, "Text encoder")
    n_vvae = node("VAELoader", {"vae_name": args.video_vae}, "Video VAE")
    n_avae = None
    if args.audio:
        n_avae = node("VAELoader", {"vae_name": args.audio_vae}, "Audio VAE")

    # --- prompt ------------------------------------------------------------
    text_ref: Any = prompt
    if args.enhance:
        n_eclip = node("CLIPLoader", {"clip_name": args.enhance_clip, "type": "ltxv",
                                      "device": "default"}, "Prompt-enhancer Gemma")
        n_gen = node(
            "TextGenerateLTX2Prompt",
            {"clip": [n_eclip, 0], "image": [n_pre, 0], "prompt": prompt,
             "max_length": 600, "sampling_mode": "off",
             "thinking": False, "use_default_template": True},
            "Expand prompt (LTX-2.5)",
        )
        # PreviewAny has no side effect but surfaces the rewritten prompt in /history
        node("PreviewAny", {"source": [n_gen, 0]}, "Expanded prompt")
        text_ref = [n_gen, 0]

    n_pos = node("CLIPTextEncode", {"clip": [n_clip, 0], "text": text_ref}, "Prompt")
    # At cfg 1.0 comfy's cfg1 optimization sets the uncond conditioning to None
    # (comfy/samplers.py sampling_function), and Guider_LTXAVDualCFG only turns that
    # optimization off when video_cfg != audio_cfg.  So with both at 1.0 the negative
    # embed is computed by a 14 GB Gemma pass and then discarded -> ~13 s for nothing.
    if args.always_encode_negative or not (math.isclose(args.cfg, 1.0) and
                                           math.isclose(args.audio_cfg, 1.0)):
        n_neg = node("CLIPTextEncode", {"clip": [n_clip, 0], "text": negative}, "Negative")
    else:
        n_neg = n_pos
    n_cond = node("LTXVConditioning", {"positive": [n_pos, 0], "negative": [n_neg, 0],
                                      "frame_rate": float(fps)}, "LTXV conditioning")

    # --- latents -----------------------------------------------------------
    n_vlat = node("EmptyLTXVLatentVideo", {"width": base_w, "height": base_h,
                                           "length": frames, "batch_size": 1},
                  f"Empty video latent {base_w}x{base_h}x{frames}")
    n_i2v = node("LTXVImgToVideoInplace", {"vae": [n_vvae, 0], "image": [n_pre, 0],
                                           "latent": [n_vlat, 0],
                                           "strength": args.strength, "bypass": False},
                 f"First-frame conditioning (strength {args.strength})")

    audio = bool(args.audio)
    if audio:
        n_alat = node("LTXVEmptyLatentAudio", {"frames_number": frames,
                                               "frame_rate": float(fps),
                                               "batch_size": 1,
                                               "audio_vae": [n_avae, 0]},
                      "Empty audio latent")
        n_av = node("LTXVConcatAVLatent", {"video_latent": [n_i2v, 0],
                                           "audio_latent": [n_alat, 0]}, "Pack A/V latent")
    else:
        n_av = n_i2v

    # --- pass 1 ------------------------------------------------------------
    n_noise = node("RandomNoise", {"noise_seed": seed}, f"Noise seed {seed}")
    n_sampler = node("KSamplerSelect", {"sampler_name": args.sampler}, "Sampler")
    n_sigmas = node("ManualSigmas", {"sigmas": SIGMAS[args.steps]}, f"Sigmas ({args.steps} steps)")
    if audio:
        n_guider = node("LTXVDualCFGGuider", {"model": [n_unet, 0], "positive": [n_cond, 0],
                                              "negative": [n_cond, 1],
                                              "video_cfg": args.cfg, "audio_cfg": args.audio_cfg},
                        "Dual CFG guider")
    else:
        n_guider = node("CFGGuider", {"model": [n_unet, 0], "positive": [n_cond, 0],
                                      "negative": [n_cond, 1], "cfg": args.cfg}, "CFG guider")
    n_s1 = node("SamplerCustomAdvanced", {"noise": [n_noise, 0], "guider": [n_guider, 0],
                                          "sampler": [n_sampler, 0], "sigmas": [n_sigmas, 0],
                                          "latent_image": [n_av, 0]}, "Pass 1 (base)")

    if audio:
        n_sep1 = node("LTXVSeparateAVLatent", {"av_latent": [n_s1, 0]}, "Unpack A/V (1)")

    # --- pass 2: latent x2 upscale + short refine --------------------------
    if refine:
        n_upm = node("LatentUpscaleModelLoader", {"model_name": args.upscaler}, "Latent upscaler x2")
        n_up = node("LTXVLatentUpsampler", {"samples": [n_sep1, 0] if audio else [n_s1, 0],
                                            "upscale_model": [n_upm, 0], "vae": [n_vvae, 0]},
                    f"Upsample latents -> {width}x{height}")
        n_i2v2 = node("LTXVImgToVideoInplace", {"vae": [n_vvae, 0], "image": [n_pre, 0],
                                                "latent": [n_up, 0],
                                                "strength": args.refine_strength,
                                                "bypass": False},
                      "Re-anchor first frame")
        if audio:
            n_av2 = node("LTXVConcatAVLatent", {"video_latent": [n_i2v2, 0],
                                                "audio_latent": [n_sep1, 1]}, "Pack A/V latent (2)")
        else:
            n_av2 = n_i2v2
        n_ref = int(args.refine_steps)
        n_sig2 = node("ManualSigmas", {"sigmas": refine_sigmas(n_ref)},
                      "Sigmas (refine, %d step%s)" % (n_ref, "" if n_ref == 1 else "s"))
        if audio:
            n_g2 = node("LTXVDualCFGGuider", {"model": [n_unet, 0], "positive": [n_cond, 0],
                                              "negative": [n_cond, 1],
                                              "video_cfg": args.cfg, "audio_cfg": args.audio_cfg},
                        "Dual CFG guider (refine)")
        else:
            n_g2 = node("CFGGuider", {"model": [n_unet, 0], "positive": [n_cond, 0],
                                      "negative": [n_cond, 1], "cfg": args.cfg}, "CFG guider (refine)")
        n_s2 = node("SamplerCustomAdvanced", {"noise": [n_noise, 0], "guider": [n_g2, 0],
                                              "sampler": [n_sampler, 0], "sigmas": [n_sig2, 0],
                                              "latent_image": [n_av2, 0]}, "Pass 2 (refine)")
        n_sep = node("LTXVSeparateAVLatent", {"av_latent": [n_s2, 0]}, "Unpack A/V (final)")
    else:
        n_sep = n_sep1 if audio else n_s1

    # --- decode + save -----------------------------------------------------
    if args.decode == "plain":
        n_dec = node("VAEDecode", {"samples": [n_sep, 0], "vae": [n_vvae, 0]},
                     "Decode video (untiled)")
    else:
        n_dec = node("VAEDecodeTiled", {"samples": [n_sep, 0], "vae": [n_vvae, 0],
                                        "tile_size": args.tile_size,
                                        "overlap": TILE_OVERLAP,
                                        "temporal_size": TEMPORAL_SIZE,
                                        "temporal_overlap": TEMPORAL_OVERLAP},
                     f"Decode video (tiled {args.tile_size})")
    images_ref: Any = [n_dec, 0]
    if audio:
        n_adec = node("LTXVAudioVAEDecode", {"samples": [n_sep, 1], "audio_vae": [n_avae, 0]},
                      "Decode audio")
        audio_ref: Any = [n_adec, 0]
        if args.audio_volume_db:
            audio_ref = [node("AudioAdjustVolume",
                              {"audio": [n_adec, 0], "volume": args.audio_volume_db},
                              f"Audio gain {args.audio_volume_db:+d} dB"), 0]
        n_cvid = node("CreateVideo", {"images": images_ref, "fps": float(fps),
                                      "audio": audio_ref}, "Create video")
    else:
        n_cvid = node("CreateVideo", {"images": images_ref, "fps": float(fps)}, "Create video")
    node("SaveVideo", {"video": [n_cvid, 0], "filename_prefix": args.filename_prefix,
                       "format": "auto", "codec": "auto"}, "Save video")
    return g


def validate_graph(g: dict) -> None:
    """Cheap pre-flight: catch links that were meant to be [node, slot] but ended
    up as the literal node-id string (a silent 'my video ignored my prompt' bug)."""
    bad = [f"  {nid} ({v['class_type']}).{k} = '{val}'  -> did you mean ['{val}', 0]?"
           for nid, v in g.items() for k, val in v["inputs"].items()
           if isinstance(val, str) and val in g]
    if bad:
        raise SystemExit("!! graph looks mis-wired:\n" + "\n".join(bad))


# --------------------------------------------------------------------------
# cli
# --------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--image", help="path to the input photo")
    p.add_argument("-p", "--prompt", help="what should happen in the video")
    p.add_argument("--prompt-file", help="read the prompt from a file instead")
    p.add_argument("-d", "--duration", type=float, default=5.0, help="seconds of video (default 5)")

    g = p.add_argument_group("size / motion")
    g.add_argument("--fps", type=int, default=24, help="frames per second (default 24)")
    g.add_argument("--width", type=int, help="final width (px). Overrides --megapixels with --height")
    g.add_argument("--height", type=int, help="final height (px)")
    g.add_argument("--megapixels", type=float, default=0.65,
                   help="derive W/H from the photo aspect ratio at this MP (default 0.65)")
    g.add_argument("--upscale", action=argparse.BooleanOptionalAction, default=True,
                   help="2-stage: render half res then latent-upscale x2 (default on, much sharper)")
    g.add_argument("--strength", type=float, default=0.7,
                   help="how tightly to hold the first frame, 0..1 (default 0.7; lower = more motion)")
    g.add_argument("--refine-strength", type=float, default=1.0, help="first-frame strength for pass 2")

    g = p.add_argument_group("sampling")
    g.add_argument("--steps", type=int, default=8, choices=sorted(SIGMAS), help="pass-1 steps")
    g.add_argument("--refine-steps", type=int, choices=(1, 2, 3), default=3,
                   help="model evaluations in the refine pass (default 3 = the "
                        "reference workflow); 2 saves ~1/3 of pass 2 and softens the "
                        "finest detail, 1 is a rough draft only")
    g.add_argument("--sampler", default="euler_ancestral")
    g.add_argument("--cfg", type=float, default=1.0, help="video CFG (distilled model wants 1.0)")
    g.add_argument("--audio-cfg", type=float, default=1.0)
    g.add_argument("--seed", type=int, default=42, help="-1 for random")

    g = p.add_argument_group("features")
    g.add_argument("--audio", action=argparse.BooleanOptionalAction, default=True,
                   help="generate synchronised audio too (default on)")
    g.add_argument("--enhance", action=argparse.BooleanOptionalAction, default=False,
                   help="let Gemma rewrite the prompt into a detailed LTX prompt (slower, better)")
    g.add_argument("--img-compression", type=int, default=18, help="LTXVPreprocess amount, 0-100")
    g.add_argument("--audio-volume-db", type=int, default=0,
                   help="gain on the generated audio, dB (0 = untouched, -6 to leave headroom)")
    g.add_argument("--decode", choices=["tiled", "plain"], default="tiled",
                   help="video decode; tiled is both the safe AND the faster option "
                        "on this box - plain is measured slower and has wedged the GPU")
    g.add_argument("--allow-plain-decode", action="store_true",
                   help="override the guard that refuses --decode plain (see README "
                        "'Findings': the untiled VAE decode reset the GPU and killed "
                        "the whole desktop here)")
    g.add_argument("--tile-size", type=int, default=TILE_SIZE, help="tile edge for --decode tiled")
    g.add_argument("--negative", default=DEFAULTS["negative"])
    g.add_argument("--always-encode-negative", action="store_true",
                   help="encode the negative prompt even at cfg 1.0, where it is unused "
                        "anyway (~13 s slower); implied automatically when --cfg/--audio-cfg > 1")
    g.add_argument("--preset", choices=sorted(PRESETS),
                   help="shortcut for megapixels/steps/upscale/enhance/audio; "
                        "any flag you also pass explicitly wins over the preset")

    g = p.add_argument_group("models")
    for k in ("unet", "clip", "enhance_clip", "video_vae", "audio_vae", "upscaler"):
        g.add_argument(f"--{k.replace('_', '-')}", default=DEFAULTS[k], dest=k)

    g = p.add_argument_group("server / output")
    g.add_argument("--host", default=DEFAULTS["host"])
    g.add_argument("-o", "--output", default=None, help="output file (default: <prefix>_<n>.mp4)")
    g.add_argument("--filename-prefix", default="video/ltx25", help="ComfyUI output prefix")
    g.add_argument("--timeout", type=float, default=5400.0, help="max seconds to wait")
    g.add_argument("--dry-run", action="store_true", help="print the graph and exit")
    g.add_argument("--list-models", action="store_true",
                   help="list the model filenames the server offers, then exit")
    g.add_argument("--no-progress", action="store_true",
                   help="poll /history instead of the websocket stream (no per-node timings)")
    g.add_argument("--json", action="store_true", help="print a machine-readable summary at the end")
    g.add_argument("-q", "--quiet", action="store_true")
    args = p.parse_args(argv)
    # remember what the user actually typed, so --preset cannot clobber it
    preset_keys = ("megapixels", "steps", "upscale", "enhance", "audio")
    args.explicit = {k for k in preset_keys if getattr(args, k) != p.get_default(k)}
    return args


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.preset:
        for k, v in PRESETS[args.preset].items():
            if k not in args.explicit:
                setattr(args, k, v)

    if args.list_models:
        comfy = ComfyUI(args.host, verbose=not args.quiet)
        comfy.ping()
        for cls, key, label in (("UNETLoader", "unet_name", "diffusion models"),
                                ("CLIPLoader", "clip_name", "text encoders"),
                                ("VAELoader", "vae_name", "VAEs"),
                                ("LatentUpscaleModelLoader", "model_name", "latent upscalers")):
            info = comfy.s.get(f"{comfy.host}/object_info/{cls}", timeout=30).json()
            opts = combo_options(info[cls]["input"]["required"][key])
            print(f"{label} ({cls}):")
            for o in opts:
                print(f"  {o}")
        return 0

    if not args.image:
        sys.exit("!! --image is required (or use --list-models)")
    if bool(args.prompt) == bool(args.prompt_file):
        sys.exit("!! give exactly one of --prompt / --prompt-file")
    if args.prompt_file:
        args.prompt = open(args.prompt_file, encoding="utf-8").read().strip()
    if not args.prompt:
        sys.exit("!! empty prompt")
    # VAEDecode (untiled) holds the whole clip in one fp32 buffer: measured slower
    # than tiled *and* it wedged this UMA box (amdgpu ring timeouts + resets, GNOME
    # torn down).  --dry-run stays allowed, it never touches the GPU.
    if args.decode == "plain" and not args.allow_plain_decode and not args.dry_run:
        sys.exit("!! --decode plain is refused: on this machine the untiled VAE decode "
                 "is slower than tiled (50.7 s vs 45.2 s) and has hard-wedged the GPU "
                 "(amdgpu ring reset, desktop session killed).\n"
                 "!! Use the default --decode tiled, or pass --allow-plain-decode if "
                 "you have a machine that can take it.")

    args.verbose = not args.quiet

    # ---- geometry ---------------------------------------------------------
    src_w, src_h = src_size(args.image)
    if args.width and args.height:
        width, height = args.width, args.height
    else:
        mult = 64 if args.upscale else 32
        width, height = fit_dims(src_w, src_h, args.megapixels, mult)
    frames = frame_count(args.duration, args.fps)

    say = (lambda m: None) if args.quiet else (lambda m: print(m, file=sys.stderr, flush=True))
    say(f"photo   : {args.image} ({src_w}x{src_h})")
    say(f"video   : {width}x{height} @ {args.fps} fps, {frames} frames "
        f"~{(frames / args.fps):.2f}s")
    say(f"pipeline: {'half-res ' + str(width // 2) + 'x' + str(height // 2) + ' + latent x2 refine' if args.upscale else 'single pass'}"
        f", {args.steps} steps, audio={'on' if args.audio else 'off'}, "
        f"enhance={'on' if args.enhance else 'off'}, seed={args.seed}")

    graph = build_graph(os.path.basename(args.image), args.prompt, args.negative,
                        frames, args.fps, width, height, args)
    if args.dry_run:
        print(json.dumps(graph, indent=2))
        return 0

    comfy = ComfyUI(args.host, verbose=args.verbose)
    comfy.ping()
    uploaded = comfy.upload(args.image)
    graph = build_graph(uploaded, args.prompt, args.negative, frames, args.fps, width, height, args)
    validate_graph(graph)

    t0 = time.time()
    node_times: dict[str, float] = {}
    node_order: list[str] = []
    pid = history = None
    if not args.no_progress:
        pid, history, node_order, node_times = comfy.run_ws(graph, args.timeout)
    if history is None:
        if pid is None:
            pid = comfy.submit(graph)
        history = comfy.wait(pid, timeout=args.timeout)
    elapsed = time.time() - t0

    # server-side timings from the history status messages
    run_ms = None
    msgs = history.get("status", {}).get("messages", [])
    stamps = {m[0]: m[1].get("timestamp") for m in msgs if isinstance(m, (list, tuple)) and len(m) > 1}
    if "execution_start" in stamps and "execution_success" in stamps:
        run_ms = (stamps["execution_success"] - stamps["execution_start"]) / 1000.0

    name, blob = comfy.fetch_output(history, args.output)
    secs_out = frames / args.fps

    say("")
    say(f"done    : {name}  ({len(blob) / 1e6:.2f} MB)")
    say(f"render  : {elapsed:.1f}s wall" + (f", {run_ms:.1f}s in ComfyUI" if run_ms else ""))
    say(f"speed   : {secs_out / elapsed * 60:.1f} video-seconds per minute "
        f"({elapsed / secs_out:.1f}s per video-second)")

    for out in history.get("outputs", {}).values():
        for txt in out.get("text", []) or []:
            body = txt if isinstance(txt, str) else " ".join(map(str, txt))
            if len(body) > 40:
                say("")
                say(f"expanded prompt (Gemma): {body[:600]}"
                    + (" …" if len(body) > 600 else ""))
                break

    if node_order:
        say("")
        say("per-node timeline (start / duration, seconds):")
        starts = [node_times.get(n, 0.0) for n in node_order] + [run_ms or elapsed]
        for i, nid in enumerate(node_order):
            start, end = starts[i], starts[i + 1]
            title = graph.get(nid, {}).get("_meta", {}).get("title", "")
            cls = graph.get(nid, {}).get("class_type", "?")
            say(f"  {start:7.1f} +{max(end - start, 0.0):6.1f}  {cls:<24s} {title}")

    if args.json:
        print(json.dumps({
            "output": name, "bytes": len(blob), "prompt_id": pid,
            "width": width, "height": height, "fps": args.fps, "frames": frames,
            "duration_s": secs_out, "wall_s": round(elapsed, 1), "comfyui_s": run_ms,
            "nodes": [{"id": nid, "class_type": graph.get(nid, {}).get("class_type"),
                       "start_s": round(node_times.get(nid, 0.0), 1)}
                      for nid in node_order],
            "seed": args.seed, "steps": args.steps, "refine_steps": args.refine_steps,
            "audio": args.audio,
            "enhance": args.enhance, "upscale": args.upscale,
            "audio_volume_db": args.audio_volume_db,
            "strength": args.strength, "unet": args.unet, "clip": args.clip,
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
