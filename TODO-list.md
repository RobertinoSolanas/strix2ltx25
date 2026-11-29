# TODO-list / work log — strix2ltx25

> **Read this first after a crash.** This file is the checkpoint: it holds what was
> tried, what was measured, what is still open, and how to get the box back.
> Everything here is *measured on this machine* unless marked "untested".

Status snapshot (kept current — update the timestamp when you change anything):

| | |
|---|---|
| last update | 2026-11-29 ~21:30 CET (`git log --oneline -8` for the trail; this file is always committed together with the code it describes) |
| offline tests | `../.comfyui/bin/python tests/test_ltx_video.py` → **12/12 passed** |
| server | ComfyUI **0.46.0** on `127.0.0.1:8188`, `--highvram --disable-smart-memory --enable-manager --use-ck-attention` (the last flag is new, see T2) |
| standard 5 s render | **111.5 s warm** today · 122.3 s before ck-attention · 133.1 s before the cfg-1.0 elision · ≈ 98 s with `--refine-steps 2` (softer, drafts only) |
| box state | server restarted through `start_comfyui.sh` and verified end-to-end (see T9) |
| models | `ltx-2.5-22b-distilled-transformer-comfy-int8-convrot` (20.5 GB) + `gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot` (14.6 GB) |
| box | Strix Halo, Ryzen AI MAX+ 395 / Radeon 8060S, gfx1151, **122 GiB UMA** (iGPU addresses ~117 GiB) |

---

## 0. Recovery drill (after the desktop/agent died)

The failure mode here is a **GPU wedge, not a reboot**: the desktop and every
terminal in it die, the machine (and usually the ComfyUI server) survives.

```bash
pgrep -af "mai[n].py"                                         # server still there?
curl -s -m 5 http://127.0.0.1:8188/system_stats | head -c 200 # answers?
free -g                                                       # RAM back?
journalctl -b 0 -k --since "19:35" | grep -iE "ring .*timeout|device wedged|hogged CPU"
# bracketed pattern in EVERY pgrep/pkill here: a plain one also matches the
# command line you typed, so it kills your own session
```

* Kernel lines to look for: `svm_range_restore_work [amdgpu] hogged CPU`,
  `ring gfx_0.0.0 timeout`, `Ring gfx_0.0.0 reset succeeded`, `device wedged`.
* If the server answers → **keep it**, models are still resident, next render is warm.
* If it hangs (connection accepted, no reply) → `pkill -f "mai[n].py --highvram"`, wait
  for RAM to drop, then `cd .. && setsid nohup bash start_comfyui.sh > /tmp/comfyui.log 2>&1 &`
  and wait for `To see the GUI go to:` in the log. The first render after that is
  cold (+60…90 s while Gemma/LTXAV load) **and** pays ~10-15 s of kernel warm-up
  (see T9) — do not benchmark against it.
* After a wedge `rocm-smi`/`amd-smi` may report a nonsense VRAM total (e.g. 512 MB).
  Symptom, not a cause; ignore it or restart the server.
* Then re-run the offline tests (no GPU) before touching the renderer again.

## 1. Hard rules learned the expensive way

1. **Never `--decode plain`.** Untiled `VAEDecode` on 121 frames @ 1152×512 (fp32
   VAE, LTXAV+Gemma still resident) wedged the GPU at 19:40 and took gnome-shell,
   gdm and the agent session down with it. It is also *slower*: 50.7 s vs 45.2 s
   tiled. `ltx_video.py` now refuses it; `--allow-plain-decode` exists only for
   other, non-UMA machines. **Do not re-run this experiment.**
2. **One GPU job at a time, always under `timeout`.** A hung render holds the GPU;
   a second one queued behind it is unrecoverable without killing the server.
   And never put a `pkill -f <pattern>` and the launch of something containing that
   pattern in the same command line — `pkill` matched this session's own shell twice.
3. Keep **≥ 40 GiB free** (`free -g`) before starting a render; the pipeline peaks
   around 48 GB resident and the kernel needs room for the GTT page tables.
4. Write test renders to `/tmp/…` — `.gitignore` only ignores `/out.mp4` (line 226),
   so any other `-o foo.mp4` inside the repo shows up as a new 1 MB untracked file.
5. Re-runs that only change *post-processing* hit ComfyUI's node cache and are
   nearly free (measured 4.6 s) — that is a feature for decode/gain experiments,
   but remember it when you *want* a cold measurement: change the prompt text.
6. The `IMPORT FAILED: custom_nodes/ComfyUI-LTXVideo` line in the server log is
   expected (kornia API change) and harmless — this pipeline is comfy-core only.

## 2. Done

- [x] **Negative prompt elided at CFG 1.0 → −10 s, output bit-identical.**
  `comfy/samplers.py::sampling_function` sets `uncond_ = None` when the scale is
  1.0, and `Guider_LTXAVDualCFG` (`comfy_extras/nodes_lt.py`) only sets
  `disable_cfg1_optimization` when `video_cfg != audio_cfg`. At the distilled
  defaults (`--cfg 1.0 --audio-cfg 1.0`) the negative `CLIPTextEncode` therefore
  cost **13.3 s** of Gemma time and was discarded. `build_graph()` now points the
  negative conditioning at the positive encode in that case;
  `--always-encode-negative` restores the old graph, and cfg > 1 re-enables the
  real negative automatically.
  A/B, same seed, cold prompt: **133.1 s → 123.2 s (−7.4 %)**; identical raw frames
  (`PSNR y:inf u:inf v:inf`) and identical audio md5 → provably lossless.
  Files: `ltx_video.py` (build_graph + `--always-encode-negative`),
  `tests/test_ltx_video.py::test_negative_encode_only_when_it_is_used`.
- [x] **`--decode plain` is refused by default** + `--allow-plain-decode` override;
  help text corrected (it used to claim plain was "faster"). Covered by
  `test_plain_decode_is_refused`. `--dry-run` still builds the plain graph.
- [x] README: new flag rows, findings rewritten, GPU-wedge troubleshooting added.
- [x] Earlier: `--list-models` accepts both ComfyUI 0.46 `/object_info` combo
  shapes; sample photo vendored into `input/` so the quick start is self-contained.

## 3. Open — where the time actually goes

Reference run (5 s @ 1152×512, standard preset, negative elided, warm server):

```
 CLIPTextEncode (prompt)      13.2 s   ← 14.6 GB Gemma load, once per prompt
 Pass 1  (576×256, 8 steps)   22.8 s
 Pass 2  (1152×512, 4 steps)  37.6 s   ┐ 61 % of the render
 VAEDecodeTiled               30.8 s   ┘
 audio decode + SaveVideo       4.6 s
 total                       111.5 s
```

Order = best expected gain ÷ risk. **Do them one at a time, never two renders in one
shell loop** (that is what killed the box: the loop kept going into `plain`).
The two flags left are measured and closed: triton off, ck-attention on.

- [x] **T1 — tile sweep: 768 stays the winner, and the decode lever is flat.**
  Same prompt, same seed, node cache warm, so only `VAEDecodeTiled` re-ran:

  | `--tile-size` | `VAEDecodeTiled` | note |
  |---|---|---|
  | 512 | 33.3 s | slower, no memory headroom gained that we need |
  | **768** | **31.5 s** | current default, keep |
  | 1024 | *deliberately not run* | at 1152×512 a 1024 tile covers ~88 % of the frame → effectively the untiled decode that wedged the box |

  Nothing to win here; ~32 s is the cost of decoding 121 frames.
- [x] **T2 — `--use-ck-attention` is a real −8.8 % and is now the default.**
  Server log flips to `Using Comfy Kitchen attention` (the `hip` ck backend provides
  it; `sol_attn` is in its capability list). Same prompt/seed/geometry:

  | | Pass 1 | Pass 2 | sampling | decode | wall |
  |---|---|---|---|---|---|
  | pytorch SDPA (before) | 23.5 s | 45.1 s | 68.6 s | 31.5 s | **122.3 s** |
  | ck attention, cold | 27.1 s | 36.9 s | 64.0 s | 30.9 s | 122.9 s |
  | ck attention, warm | 22.8 s | **37.6 s** | 60.4 s | 30.8 s | **111.5 s** |

  **Quality gate passed:** `tools/eval_output.py` against the source photo gives
  SSIM 0.9337 / PSNR 31.12 dB (prompt X) and 0.9326 / 31.03 dB (prompt Y) with ck,
  vs 0.9332 / 31.08 and 0.9339 / 31.18 with SDPA — indistinguishable. Output is not
  bit-identical (renders differ at PSNR 29–31 dB from each other): a different
  attention kernel changes the sampler trajectory, so a plain `psnr` diff is *not*
  a valid pass/fail here — use the fidelity metrics.
  Adopted in `start_comfyui.sh` (both copies). `sageattention`/`flash_attn` are not
  installed, so those flags remain dead ends.
- [ ] **T2b — does ck-attention help more at `--preset quality`?** Only the standard
  geometry was measured. If the gain scales with token count, the benefit is bigger
  where the render is slowest. Low risk, ~6 min.
- [x] **T3 — triton backend measured: no gain, costs a cold-start penalty → leave OFF.**
  Restarted the server with `--enable-triton-backend` (log confirmed
  `backend triton: … disabled: False`) and re-rendered the reference geometry:

  | run | Pass 1 | Pass 2 | decode | wall | output |
  |---|---|---|---|---|---|
  | baseline (pytorch SDPA, no triton) | 23.5 s | 45.1 s | 31.5 s | 122.3 s | reference |
  | triton, **first** run after restart | 29.6 s | 45.0 s | 31.3 s | 138.4 s | PSNR `inf`, SSIM 1.0 |
  | triton, warm (fresh prompt) | 23.6 s | 44.9 s | 32.5 s | 121.3 s | — |

  Steady state is identical; the extra 6 s on the first run is triton kernel
  compilation. Output is bit-identical either way, so the kernels are correct — they
  are just not faster than what ROCm already does on gfx1151. **Keep the default
  (off)**; `start_comfyui.sh` unchanged.
- [ ] **T3b — (dropped unless something changes)** the ck `hip` backend is what is
  doing the work today; revisit only if comfy-kitchen or ROCm is upgraded.

_Original note, kept for context:_
  `comfy/quant_ops.py` disables comfy-kitchen's triton backend unless the server gets
  **`--enable-triton-backend`** (`comfy/cli_args.py`). Current backend state from the
  log: `hip` enabled ✔ (so we are already on the AMD fast path for quant ops),
  `eager` enabled, `triton` available but opt-in, `cuda` disabled. It advertises
  `rms_rope`, `adaln`, `int8_linear`, `quantize_mxfp8`, `convrot_w4a4_linear` —
  exactly the ops this int8-convrot model uses, so it is the most promising of all
  the server-side levers. Restart with `--enable-triton-backend`, compare sampling.
- [x] **T4 — node cache works; use it as an iteration trick (36 s instead of 122 s).**
  With an identical prompt/seed/geometry, everything upstream of the changed node is
  cached: a decode-only re-run measured **36.1 s** (31.5 s decode + 3.1 s save).
  Earlier note in this file claiming the opposite was wrong — those runs changed the
  prompt text, and a new prompt invalidates CLIP *and* both sample passes, so
  nothing can be reused. `--cache-none/--cache-lru` therefore need no tuning.
  **Recipe:** to benchmark decode/mux/gain changes, keep `-p` byte-identical.

- [ ] **T8 — `TEMPORAL_SIZE = 4096` means no temporal chunking.** `ltx_video.py:82`
  decodes all 121 frames in one temporal chunk and only tiles spatially — which is
  why the untiled variant could wedge the GPU. Lowering `TEMPORAL_SIZE` (e.g. 32
  frames per chunk) is the memory-safety valve if we ever want lower memory; it has
  **not** been measured for speed, and temporal overlaps can band the output.
- [x] **T5 — refine pass: `--refine-steps` added, default deliberately left at 3.**
  Was a hardcoded constant; now `refine_sigmas(steps)` + the flag (1/2/3, default 3
  reproduces the old schedule byte for byte, so cached graphs and the reference
  workflow are unaffected). Because the node cache does the isolation for us, the
  A/B only re-ran pass 2 + decode:

  | `--refine-steps` | Pass 2 | est. full render | sharpness (last frame) | ratio vs photo | fidelity |
  |---|---|---|---|---|---|
  | 3 (default) | 37.6 s | 111.5 s | 66.8 | **1.065** | PSNR 31.03 / SSIM 0.9326 |
  | 2 | **24.6 s** | ≈ 98 s | 59.7 | **0.952** | PSNR 31.12 / SSIM 0.9329 |

  The renders are otherwise the same shot (PSNR 38 dB, SSIM 0.988, motion 16.8 vs
  17.2), and fidelity does not notice the difference at all — only sharpness does:
  3 steps lands slightly *sharper* than the source photo, 2 steps slightly softer.
  So it is a real detail trade, not a free −12 %: **keep 3 for final renders, use 2
  when iterating.** 1 step is untested (≈ 12 s of pass 2) and expected to be mushier
  still — for drafts `--no-upscale`/`--preset draft` is the better tool anyway.
- [x] **T5a — `tools/eval_output.py` now measures sharpness** (`sharpness_first`,
  `sharpness_last`, `sharpness_source_photo`, `sharpness_ratio_last_vs_source`):
  variance of the Laplacian of luma via numpy. Needed because PSNR/SSIM against the
  source photo *reward* blur, so they are blind to exactly the trade T5 makes.
- [ ] **T6 — `--fp16-vae` / `--cpu-vae` server flags** for the 32 s decode. On UMA
  fp16 VAE trades a bit of quality for memory pressure; measure before adopting.
- [ ] **T7 — housekeeping:** `out.mp4` is already ignored (`.gitignore:226 /out.mp4`);
  do **not** blanket-ignore `*.mp4`, the `tests/*.mp4` renders are deliberately
  tracked. Open question only: should the vendored test videos stay in git?

### Explicitly NOT worth trying
* `--gpu-only` / `--highvram` style tuning — the renderer peaks at ~48 GB of the
  ~117 GiB the iGPU can address; memory residency is not the bottleneck.
* `--decode plain` (see rule 1).
* More steps at the same geometry: the model is distilled, 8 sigmas is its schedule.

- [x] **T9 — shipped configuration verified end-to-end after restoring the launcher.**
  Killed the experiment server, relaunched with `bash ../start_comfyui.sh`, log
  shows `Using Comfy Kitchen attention` (and the expected harmless
  `IMPORT FAILED: ComfyUI-LTXVideo`), then a plain default run on the quick-start
  prompt: **125.9 s**, 121 frames @ 1152×512, all `eval_output.py` checks pass —
  PSNR 31.29 dB / SSIM 0.9373 vs the photo, sharpness ratio 1.01, motion 35.8,
  audio −27.2 dB mean / −5.3 dB peak (`/tmp/final_check.mp4`).
  **Caveat for benchmarking: the first render after a server restart is ~10–15 s
  slower** (pass 1 27.1 s here vs 22.8 s warm) while ROCm/torch warm up their
  kernels. Always compare warm-to-warm, or cold-to-cold.

## 4. Recipes

```bash
# offline unit tests (no server, no GPU) — always safe
../.comfyui/bin/python tests/test_ltx_video.py

# print the graph without touching the GPU
../.comfyui/bin/python ltx_video.py -i input/barcelona.jpg -p "x" -d 1 --dry-run | head

# what the server accepts for --unet/--clip/--*-vae
../.comfyui/bin/python ltx_video.py --list-models

# reference render (the numbers above)
timeout 400 ../.comfyui/bin/python ltx_video.py -i input/barcelona.jpg \
    -p "Slow cinematic push-in over the city at golden hour; clouds drift, traffic crawls" \
    -d 5 -o /tmp/ref.mp4

# identical-output check (what proved the elision lossless)
ffmpeg -v error -i /tmp/a.mp4 -i /tmp/b.mp4 -lavfi psnr -f null - 2>&1 | tail -1
for f in /tmp/a.mp4 /tmp/b.mp4; do ffmpeg -v error -i $f -map 0:a:0 -c pcm_s16le -f wav - 2>/dev/null | md5sum; done

# quality / motion / loudness of a render
../.comfyui/bin/python tools/eval_output.py /tmp/ref.mp4

# pixel-diff a kernel/flag experiment against the current baseline
ffmpeg -v error -i /tmp/dec_t768.mp4 -i /tmp/new.mp4 -lavfi psnr -f null - 2>&1 | tail -1

# A/B a server-side flag: ONE flag per restart, one render per restart
cd ~/Documents/development/comfyui_flu2_strix_halo
# NOTE the bracket: pkill -f matches whole command lines, and a plain pattern also
# matches the shell running the pkill -> it kills your own session (learned once).
pkill -f "mai[n].py --highvram"; sleep 8; free -g | head -2
HSA_ENABLE_SDMA=0 HSA_XNACK=1 setsid nohup python ComfyUI/main.py \
    --highvram --disable-smart-memory --use-ck-attention > /tmp/comfyui_ck.log 2>&1 &
# wait for "To see the GUI go to", then the reference render (first one is cold)
cd strix2ltx25 && timeout 500 ../.comfyui/bin/python ltx_video.py -i input/barcelona.jpg \
    -p "Aerial drift over a rooftop garden at dusk, string lights sway, nonce-default" \
    -d 5 -o /tmp/ck.mp4 2>&1 | grep -E "^render|Sampler|CLIPText|VAEDecode"
```

Current baseline (same prompt/seed, tile 768, ck `hip` backend **+ ck-attention**):
`CLIPTextEncode 13.2 s · Pass 1 22.8 s · Pass 2 37.6 s · decode 30.8 s ·
SaveVideo 3.0 s · 111.5 s wall` — reference file `/tmp/ck2.mp4`.
Old pytorch-SDPA baseline for comparison: 13.3 / 23.5 / 45.1 / 31.5 / 3.1 =
**122.3 s**, reference file `/tmp/dec_t768.mp4` (prompt X) and `/tmp/tri2.mp4`
(prompt Y). Note `/tmp/*` is not durable — re-render the baseline if the box ate it.

## 5. Change log

| when | what | result |
|---|---|---|
| 2026-11-29 19:33 | A/B `--always-encode-negative` on/off, cold prompt | 133.1 s vs 123.2 s, PSNR `inf` → elision is free |
| 2026-11-29 19:40 | `for dec in tiled plain` loop on 0.46 | `tiled` finished (`/tmp/dec_tiled.mp4`), **`plain` wedged the GPU**, desktop + agent session died, box stayed up |
| 2026-11-29 19:52 | post-mortem via `journalctl -b 0 -k`, guard added, this file written | refuse `--decode plain`, 11/11 tests |
| 2026-11-29 20:0x | tile sweep 512 vs 768 (cache-warm, decode-only) | 33.3 s vs 31.5 s → keep 768; 1024 skipped as wedge-prone |
| 2026-11-29 20:0x | identical-prompt re-run | **36.1 s** — node cache works, corrects the earlier note |
| 2026-11-29 20:0x | venv/flag audit | `sageattention`/`flash_attn` absent; ck `hip` backend already on; triton gated behind `--enable-triton-backend` |
| 2026-11-29 20:2x | `--enable-triton-backend` A/B (restart + 2 renders) | steady state identical (23.6/44.9 vs 23.5/45.1), PSNR `inf`; first run +6 s kernel compile → **left off** |
| 2026-11-29 20:3x | `pkill -f` bit me a second time (the launch command in the same shell line matched its own pattern) | kill and launch must be **separate** commands, and use `mai[n].py` |
| 2026-11-29 20:4x | `--use-ck-attention` A/B (restart + 2 renders + fidelity gate) | **122.3 s → 111.5 s**, SSIM 0.933 vs 0.934 → **adopted**, both `start_comfyui.sh` copies updated |
| 2026-11-29 21:0x | `--refine-steps 2` A/B (cache-isolated, pass 2 only) + new sharpness metric | −13 s but sharpness ratio 1.065 → 0.952 → **default stays 3**, flag documented |
| 2026-11-29 21:0x | added `refine_sigmas()` + `--refine-steps`, `sharpness()` to eval_output | 12/12 offline tests |
| 2026-11-29 21:2x | server restored via `start_comfyui.sh`, default run + full eval | 125.9 s cold, every check PASS; first-run-after-restart is +10-15 s |
| earlier (Oct 19) | first full benchmark sweep A…H, tiled-vs-untiled decode | see README "Measured on this machine" |

## 6. If you are picking this up cold

Speed work on the current pipeline is finished: **133.1 s → 111.5 s** for a standard
5 s render, everything measured and committed, the box is running the documented
launcher. What is left, best first:

1. **T2b** — does ck-attention help more at `--preset quality` (0.9 MP, enhance)?
   ~6 min, low risk, could be a bigger absolute win than the 11 s found here.
2. **T8** — `TEMPORAL_SIZE = 4096` means the decode never chunks in time; lowering it
   is the memory valve, and the only untested way to make the 31 s decode cheaper
   *and* safer. Watch for banding at the temporal overlap.
3. **T6** — `--fp16-vae` server flag for that same 31 s decode; gate on
   `sharpness`/fidelity, not on a pixel diff.
4. `--enhance` still costs ~17 s per prompt and loosens fidelity (SSIM 0.68 vs 0.96);
   if it stays opt-in, consider making it write the expanded prompt back so a re-run
   can skip Gemma (cache-friendly, no quality change).

Ground rules before anything touches the GPU: read §1, keep one job at a time, put a
`timeout` on it, and commit as soon as a measurement lands.
