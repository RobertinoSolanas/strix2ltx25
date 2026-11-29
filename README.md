# ltx_video.py — photo + prompt + duration → video (LTX‑2.5 on local ComfyUI)

Command-line image-to-video for the ComfyUI install one level up
(`../ComfyUI`), using **LTX-2.5 22b distilled** with native `comfy-core` nodes
only — no custom nodes required (the `ComfyUI-LTXVideo` pack in this install is
currently broken by a kornia change, and this pipeline deliberately does not
need it).

```
photo ─┐
       ├─► upload ─► /prompt (ComfyUI HTTP API) ─► wait ─► .mp4 (H.264 + AAC)
prompt ┘
```

## Quick start

```bash
COMFY=~/Documents/development/comfyui_flu2_strix_halo

# 1. server — the script uses absolute paths, so it works from anywhere.
#    It has no shebang, so invoke it through bash.
bash $COMFY/start_comfyui.sh            # e.g.  ... > /tmp/comfyui.log 2>&1 &

# 2. five seconds of video from a photo, with sound (bare defaults == --preset standard)
#    input/barcelona.jpg ships with this repo, so the example needs nothing
#    outside the checkout except the ComfyUI install itself.
cd $COMFY/strix2ltx25
../.comfyui/bin/python ltx_video.py \
    -i input/barcelona.jpg \
    -p "Slow cinematic push-in over the city at golden hour; clouds drift, traffic crawls" \
    -d 5 -o out.mp4
```

Any other photo works too — pass `-i /path/to/photo.jpg`; it is uploaded to
ComfyUI's `input/` for you (`../input/…` still works on this machine).

`--dry-run` prints the exact graph without touching the GPU.
`--list-models` lists the filenames the server accepts for `--unet/--clip/--*-vae`.

**Requirements:** a running ComfyUI **0.39–0.46** with the LTX‑2.5 weights, plus
`requests`; `aiohttp` is used for the websocket progress stream (skip it with
`--no-progress`), and Pillow is used opportunistically to read the photo's pixel
size (falls back to 1920×1080 if missing). All three are already in the ComfyUI
venv, which is why the examples call `../.comfyui/bin/python`.

## What it builds

```
LoadImage → LTXVPreprocess → [Gemma prompt expander] → CLIPTextEncode (+negative)
                              → LTXVConditioning(frame_rate)
EmptyLTXVLatentVideo(half res) + LTXVEmptyLatentAudio → LTXVImgToVideoInplace(strength)
                              → LTXVConcatAVLatent → SamplerCustomAdvanced(8 distilled sigmas)
        → [LTXVLatentUpsampler ×2 → re-anchor first frame → short 4-sigma refine pass]
        → LTXVSeparateAVLatent → VAEDecodeTiled + LTXVAudioVAEDecode
        → CreateVideo(fps) → SaveVideo
```

Two passes (render at half resolution, latent-upscale ×2, short refine) is what
the reference *Image to Video (LTX-2.5)* workflow in this install does; it is on
by default and gives noticeably sharper results than a single pass at final size.
Duration is snapped onto the VAE's `8n+1` frame grid (`5 s @ 24 fps → 121 frames`).

## Options that matter

| flag | default | note |
|---|---|---|
| `-i/--image` | – | photo, becomes frame 0 (uploaded to ComfyUI's `input/`) |
| `-p/--prompt`, `--prompt-file` | – | what should happen |
| `-d/--duration` | 5 | seconds; snapped to `8n+1` frames |
| `--fps` | 24 | |
| `--width/--height` \| `--megapixels` | 0.65 | W/H derived from the photo's aspect ratio, snapped to 64 |
| `--upscale / --no-upscale` | on | the half-res + latent-×2 refine two-pass scheme |
| `--strength` | 0.7 | how tightly to hold the first frame — lower = more motion, less fidelity |
| `--audio / --no-audio` | on | LTX-2.5 synthesises synchronised sound |
| `--audio-volume-db` | 0 | gain; `-6` leaves headroom (peaks can hit 0 dB) |
| `--enhance / --no-enhance` | off | Gemma rewrites your one-liner into a long LTX prompt (+~17 s) |
| `--steps` | 8 | pass-1 sigma schedule (4 / 6 / 8) |
| `--refine-steps 1\|2\|3` | 3 | evaluations in the refine pass; 2 saves 13 s but costs ~11 % sharpness (measured — see findings) |
| `--seed` | 42 | `-1` for random |
| `--cfg`, `--audio-cfg` | 1.0 | the distilled model wants 1.0; above 1.0 the negative prompt comes back automatically |
| `--always-encode-negative` | off | encode the negative even at cfg 1.0, where ComfyUI discards it (−10 s for nothing, see findings) |
| `--decode tiled\|plain` | tiled | measured: **tiled is faster here**; `plain` is refused unless you pass `--allow-plain-decode` (it wedged this GPU) |
| `--preset draft\|standard\|quality` | – | any flag you pass explicitly beats the preset |
| `-o`, `--filename-prefix`, `--host`, `--timeout`, `--json`, `--dry-run`, `--list-models`, `--no-progress`, `-q` | | |

Presets: `draft` = 0.40 MP, single pass, silent. `standard` = 0.65 MP, ×2 refine,
audio. `quality` = 0.90 MP, ×2 refine, audio + Gemma prompt expansion.

## Measured on this machine

Strix Halo (Ryzen AI MAX+ 395 / Radeon 8060S, gfx1151, 122 GiB UMA),
ComfyUI 0.39–0.46, `ltx-2.5-22b-distilled-transformer-comfy-int8-convrot` +
`gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot`, server launched with the
existing `start_comfyui.sh` flags (`--highvram --disable-smart-memory`, plus
`--use-ck-attention` since 2026-11-29 — the A–H table below predates that and the
cfg-1.0 negative elision, so today's defaults are ~16 % faster, see findings).

| # | settings | output | wall | per video-sec |
|---|---|---|---|---|
| A | draft, 960×416, 2.04 s, silent | 0.36 MB | 88.7 s *(cold: models from disk)* | 43.5 s |
| A2 | draft, 960×416, 1.04 s, silent | 0.18 MB | 20.6 s *(warm)* | 19.8 s |
| B | standard, 1216×512, 5.04 s, audio | 1.38 MB | 140.5 s | 27.9 s |
| C | quality, 768×1152, 5.04 s, audio + Gemma | 1.48 MB | 326.4 s | 64.7 s |
| E | standard + Gemma, 1088×576, 3.04 s, audio | 2.09 MB | 107.0 s | 35.2 s |
| F | standard, 1152×512, 5.04 s, audio | 1.38 MB | 131.3 s | 26.0 s |
| G | = F + `--audio-volume-db -6` | 1.38 MB | **4.6 s** (ComfyUI cache) | — |
| H | bare defaults (no `--preset`, = standard), 1152×512, 5.04 s, audio — re-run on 0.46 | 1.06 MB | 154.9 s | 30.7 s |

Where the time goes (F, 5 s @ 1152×512, from the websocket timeline; H is the
same geometry re-measured on ComfyUI 0.46 — same shape, noisier VRAM state):

```
                                F        H
 CLIPTextEncode             13.4 s    26.0 s   (loads the 14.6 GB Gemma text encoder)
 Pass 1  (576×256, 8 steps) 23.3 s    29.1 s
 LTXVLatentUpsampler ×2      0.6 s     0.7 s
 Pass 2  (1152×512, 4 steps) 44.9 s    45.0 s
 audio decode                 1.6 s     1.6 s
 VAEDecodeTiled              41.6 s    31.4 s   ← second biggest cost, worth a look
 SaveVideo (h264+aac mux)     3.2 s     3.1 s
 total                      129.8 s   153.3 s
```

Output verification (`tools/eval_output.py`, ffmpeg PSNR/SSIM/volumedetect):

| render | PSNR vs source photo (frame 0) | SSIM | motion¹ | audio |
|---|---|---|---|---|
| A | 30.5 dB | 0.935 | 24.2 | – |
| B | 33.5 dB | 0.958 | 51.1 | −17.4 dB mean |
| C | 31.2 dB | 0.951 | 37.3 | −25.7 dB mean |
| E (Gemma) | 27.5 dB | 0.677 | 42.5 | −35.1 dB mean |
| F | 30.8 dB | 0.932 | 49.7 | −20.1 dB mean, peak 0.0 dB |
| G (= F −6 dB) | 30.8 dB | 0.932 | 49.7 | −26.1 dB mean, peak −5.3 dB |
| H (defaults, 0.46) | 31.1 dB | 0.936 | 43.6 | −29.1 dB mean, peak −11.7 dB |

¹ mean absolute luma difference between first and last frame — ~0 would mean the
model froze the image. Every render moves; every render keeps the photo
recognisable (SSIM ≥ 0.93 except the Gemma-expanded one, which reinterprets more).

**Reference point:** the pre-existing *Image to Video (LTX-2.5)* UI workflow on
this box took **623 s** for 10.4 s @ 1280×720 (audio + enhancement) ≈ 60 s per
video-second — the same ballpark as `--preset quality`.

## Findings from the measurements

* **At cfg 1.0 the negative prompt is dead weight, so it is not encoded at all
  (−10 s, bit-identical output).** `comfy/samplers.py::sampling_function` sets
  `uncond_ = None` whenever the scale is 1.0, and `Guider_LTXAVDualCFG`
  (`comfy_extras/nodes_lt.py`) only switches that optimization off when
  `video_cfg != audio_cfg`. With the distilled model's default `--cfg 1.0
  --audio-cfg 1.0`, the negative `CLIPTextEncode` therefore cost 13.3 s of Gemma
  time and was thrown away. `build_graph()` now wires the negative conditioning to
  the *positive* encode in exactly that case, and `--always-encode-negative` brings
  the old behaviour back. Cold-prompt A/B, same seed: **133.1 s → 123.2 s
  (−7.4 %)** with provably identical output — PSNR `inf` over the raw frames and
  identical md5 on the decoded audio. It re-enables itself the moment
  `--cfg`/`--audio-cfg` > 1, where the embed is genuinely used.
* **Tiled VAE decode beats untiled here — and untiled is dangerous.** Same latents
  (cache), same geometry: `VAEDecodeTiled` 45.2 s vs `VAEDecode` **50.7 s**, so
  `--decode tiled` stays the default even though this box has 122 GiB to spare.
  It is also a safety issue, not just a speed one: re-measuring `plain` on 0.46
  (121 frames @ 1152×512, fp32 VAE, with the 20.5 GB LTXAV and 14.6 GB Gemma still
  resident) wedged the GPU mid-decode. Kernel log: `svm_range_restore_work
  [amdgpu] hogged CPU`, `ring gfx_0.0.0 timeout`, `Ring gfx_0.0.0 reset
  succeeded`, `device wedged` — and gnome-shell/gdm went down with it, taking the
  terminal (and the agent session) with them. The box did **not** reboot; the
  desktop died. So `main()` refuses `--decode plain` unless you pass
  `--allow-plain-decode`. Big unified memory does not make untiled decode safe.
* **`--use-ck-attention` is free speed (−8.8 %).** Comfy Kitchen attention instead
  of pytorch SDPA: refine pass 45.1 s → **37.6 s**, whole standard render
  122.3 s → **111.5 s**, first-frame fidelity unchanged (SSIM 0.9337 vs 0.9332,
  PSNR vs the source photo 31.1 dB either way). It is *not* bit-identical — a
  different attention kernel decorrelates the diffusion trajectory (the two renders
  differ at PSNR 29–31 dB: same scene, different micro-detail), which is expected
  from a chaotic sampler, hence the explicit quality gate rather than a pixel diff.
  It is now part of `start_comfyui.sh`. The alternatives are dead ends here:
  `sageattention`/`flash_attn` are not installed, and `--enable-triton-backend`
  measured as **no gain** in steady state plus ~6 s of kernel compilation on the
  first run — deliberately left off.
* **Cumulative for a standard 5 s render: 133.1 s → 111.5 s (−16 %)** — the cfg-1.0
  negative elision (−9.9 s, bit-identical output) plus ck-attention (−10.8 s). Where
  today's 111 s goes: Gemma text encode 13.2 + pass 1 22.8 + pass 2 37.6 +
  video decode 30.8 + audio & mux 4.6.
* **`--refine-steps 2` buys 13 s and spends detail — default stays 3.** The refine
  pass is 3 model evaluations on the ×2-upscaled latent. With 2, pass 2 drops
  37.6 s → 24.6 s, i.e. a full standard render ≈ 98 s (−12 %). What it costs is
  invisible to fidelity metrics (PSNR vs photo 31.12 vs 31.03 dB, SSIM 0.9329 vs
  0.9326, motion unchanged) and visible in sharpness: Laplacian variance on the
  last frame 59.7 vs 66.8, i.e. ratio to the source photo **0.95 vs 1.07** — with 3
  steps the render is slightly sharper than the input photo, with 2 it is softer.
  The two renders are otherwise the same shot (PSNR 38 dB, SSIM 0.983). Use it for
  drafts, not for the take.
* **Sharpness is now measured, not guessed** — `tools/eval_output.py` reports
  `sharpness_first/last`, `sharpness_source_photo` and their ratio, because PSNR and
  SSIM against the source photo reward blur (a soft frame matches the photo better
  than a sharp one), so any speed change that trades detail needs this metric.
* **Pass 2 + decode dominate** (~66 % of the time). `--no-upscale` roughly
  halves the sampling cost for drafts; `--preset draft` is the right choice when
  you are iterating on a prompt.
* **`--enhance` costs ~17 s** (9 s to load the small Gemma + 7–8 s to generate
  up to 600 tokens) but visibly enriches the scene description. It also loosens
  fidelity to the photo (E: SSIM 0.68 vs B: 0.96) — combine it with a higher
  `--strength` if the subject must stay exact.
* **Generated audio can peak at 0 dB.** Use `--audio-volume-db -6`.
* ComfyUI's node cache makes re-runs with changed *post-processing* nearly free
  (test G: 4.6 s for a full re-encode).
* ComfyUI 0.46 changed some `/object_info` combos from `[[names], {cfg}]` to
  `["COMBO", {"options": [names]}]` (and both shapes now coexist on one server).
  `--list-models` handles either via `combo_options()`; older builds of this
  script died there with `'str' object has no attribute 'values'`.
* Rendered audio level is content-dependent — test F peaked at 0 dB, test H at
  −11.7 dB. `--audio-volume-db -6` is still the safe default habit.

## Files

```
ltx_video.py                 the CLI
input/barcelona.jpg          sample photo for the quick start (== tests/frames/B_input.jpg)
start_comfyui.sh             server launcher (ROCm/UMA flags); copy of ../start_comfyui.sh
TODO-list.md                 work log + open tasks, kept current so a GPU wedge
                             cannot lose the thread — read this first
tests/test_ltx_video.py      12 offline tests, no server needed:
                             ../.comfyui/bin/python tests/test_ltx_video.py
tools/eval_output.py         PSNR / SSIM / motion / sharpness / loudness on a render
tools/flatten_workflow.py    UI-workflow → API-graph converter (used to reverse
                             engineer the reference LTX-2.5 subgraph)
tools/LTX2-5.api.json        that flattened reference graph, kept as a spec
tests/*.mp4, tests/frames/   rendered test material
```

Anything you render lands where `-o` says; with no `-o` the server's own name is
reused in the cwd, and `.gitignore` (stock Python template) does **not** exclude
video files — point `-o` at a scratch dir, or add `*.mp4`, if you want a clean
`git status`.

## Troubleshooting

* `ComfyUI not reachable` → start `bash ../start_comfyui.sh`, or fix `--host`.
* `Value not in list … unet_name` → run `--list-models` and copy the exact name.
* `'str' object has no attribute 'values'` inside `--list-models` → pre-0.46
  parsing of `/object_info`; current `combo_options()` accepts both combo shapes.
* `IMPORT FAILED: custom_nodes/ComfyUI-LTXVideo` in the server log is expected
  (kornia API change) and harmless here — this pipeline only uses comfy-core.
* Mis-wired graphs (a link that ended up as a literal string) are caught before
  submission by `validate_graph()`.
* Long silences from the server (Gemma expansion, VAE decode) are normal; the
  progress reader prints `working (no step progress yet)` instead of giving up.
* The renderer keeps everything resident: peak ≈ 48 GB of the ~117 GiB that the
  iGPU can address, so `--highvram`/`--gpu-only` style flags are not the
  bottleneck for this pipeline.
* **The whole desktop vanishing mid-render = GPU wedge, not a crash of the box.**
  Check `journalctl -b 0 -k | grep -iE 'ring .* timeout|device wedged'`. The
  ComfyUI server usually survives it (`curl 127.0.0.1:8188/system_stats`); the
  foreground shell does not. Known trigger here: `--decode plain`.
* After a wedge, `rocm-smi`/`amd-smi` may report a nonsense VRAM total until the
  server is restarted — that is a symptom, not a reason to reboot.
