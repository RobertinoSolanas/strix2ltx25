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
cd ~/Documents/development/comfyui_flu2_strix_halo
bash start_comfyui.sh                      # 1. server (or ./start_comfyui.sh once a shebang is added)
cd project

# 2. five seconds of video from a photo, with sound
../.comfyui/bin/python ltx_video.py \
    -i ../input/barcelona.jpg \
    -p "Slow cinematic push-in over the city at golden hour; clouds drift, traffic crawls" \
    -d 5 --preset standard -o out.mp4
```

`--dry-run` prints the exact graph without touching the GPU.
`--list-models` lists the filenames the server accepts for `--unet/--clip/--*-vae`.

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
| `--seed` | 42 | `-1` for random |
| `--cfg`, `--audio-cfg` | 1.0 | the distilled model wants 1.0 |
| `--decode tiled\|plain` | tiled | measured: **tiled is faster here** (see results) |
| `--preset draft\|standard\|quality` | – | any flag you pass explicitly beats the preset |
| `-o`, `--filename-prefix`, `--host`, `--timeout`, `--json`, `--dry-run`, `--list-models`, `--no-progress`, `-q` | | |

Presets: `draft` = 0.40 MP, single pass, silent. `standard` = 0.65 MP, ×2 refine,
audio. `quality` = 0.90 MP, ×2 refine, audio + Gemma prompt expansion.

## Measured on this machine

Strix Halo (Ryzen AI MAX+ 395 / Radeon 8060S, gfx1151, 122 GiB UMA),
ComfyUI 0.39, `ltx-2.5-22b-distilled-transformer-comfy-int8-convrot` +
`gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot`, server launched with the
existing `start_comfyui.sh` flags (`--highvram --disable-smart-memory`).

| # | settings | output | wall | per video-sec |
|---|---|---|---|---|
| A | draft, 960×416, 2.04 s, silent | 0.36 MB | 88.7 s *(cold: models from disk)* | 43.5 s |
| A2 | draft, 960×416, 1.04 s, silent | 0.18 MB | 20.6 s *(warm)* | 19.8 s |
| B | standard, 1216×512, 5.04 s, audio | 1.38 MB | 140.5 s | 27.9 s |
| C | quality, 768×1152, 5.04 s, audio + Gemma | 1.48 MB | 326.4 s | 64.7 s |
| E | standard + Gemma, 1088×576, 3.04 s, audio | 2.09 MB | 107.0 s | 35.2 s |
| F | standard, 1152×512, 5.04 s, audio | 1.38 MB | 131.3 s | 26.0 s |
| G | = F + `--audio-volume-db -6` | 1.38 MB | **4.6 s** (ComfyUI cache) | — |

Where the time goes (F, 5 s @ 1152×512, from the websocket timeline):

```
 CLIPTextEncode            13.4 s   (loads the 14.6 GB Gemma text encoder)
 Pass 1  (576×256, 8 steps) 23.3 s
 LTXVLatentUpsampler ×2      0.6 s
 Pass 2  (1152×512, 4 steps) 44.9 s
 audio decode                 1.6 s
 VAEDecodeTiled              41.6 s   ← second biggest cost, worth a look
 SaveVideo (h264+aac mux)     3.2 s
 total                      129.8 s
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

¹ mean absolute luma difference between first and last frame — ~0 would mean the
model froze the image. Every render moves; every render keeps the photo
recognisable (SSIM ≥ 0.93 except the Gemma-expanded one, which reinterprets more).

**Reference point:** the pre-existing *Image to Video (LTX-2.5)* UI workflow on
this box took **623 s** for 10.4 s @ 1280×720 (audio + enhancement) ≈ 60 s per
video-second — the same ballpark as `--preset quality`.

## Findings from the measurements

* **Tiled VAE decode beats untiled here.** Same latents (cache), same geometry:
  `VAEDecodeTiled` 45.2 s vs `VAEDecode` **50.7 s** — so `--decode tiled` stays
  the default even though this box has 122 GiB of memory to spare.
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

## Files

```
ltx_video.py                 the CLI
tests/test_ltx_video.py      8 offline tests: python tests/test_ltx_video.py
tools/eval_output.py         PSNR / SSIM / motion / loudness check on a render
tools/flatten_workflow.py    UI-workflow → API-graph converter (used to reverse
                             engineer the reference LTX-2.5 subgraph)
tests/*.mp4, tests/frames/   rendered test material
```

## Troubleshooting

* `ComfyUI not reachable` → start `bash ../start_comfyui.sh`, or fix `--host`.
* `Value not in list … unet_name` → run `--list-models` and copy the exact name.
* Mis-wired graphs (a link that ended up as a literal string) are caught before
  submission by `validate_graph()`.
* Long silences from the server (Gemma expansion, VAE decode) are normal; the
  progress reader prints `working (no step progress yet)` instead of giving up.
* The renderer keeps everything resident: peak ≈ 48 GB of the ~117 GiB that the
  iGPU can address, so `--highvram`/`--gpu-only` style flags are not the
  bottleneck for this pipeline.
