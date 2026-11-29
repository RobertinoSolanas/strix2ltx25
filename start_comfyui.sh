# 1. Activate the venv
source /home/rob2/Documents/development/comfyui_flu2_strix_halo/.comfyui/bin/activate

# 2. Set ROCm runtime flags for APU memory
export HSA_ENABLE_SDMA=0   # MANDATORY: kernel-hang guard under GTT pressure on UMA
export HSA_XNACK=1         # MANDATORY: correct memory-fault semantics for GTT pages

# 3. Launch ComfyUI
#    --use-ck-attention: Comfy Kitchen attention instead of pytorch SDPA. Measured
#      on this box (gfx1151): refine pass 45.1 s -> 37.6 s, whole standard render
#      122.3 s -> 111.5 s (-8.8 %), fidelity unchanged (SSIM 0.9337 vs 0.9332,
#      PSNR vs photo 31.1 dB both) - see strix2ltx25/TODO-list.md.
#    --enable-triton-backend: measured, no gain and ~6 s of kernel compile on the
#      first run, so it is deliberately NOT set.
#    --use-sage-attention / --use-flash-attention: not possible, those packages are
#      not installed in this venv.
cd /home/rob2/Documents/development/comfyui_flu2_strix_halo/ComfyUI
python main.py --highvram --disable-smart-memory --enable-manager --use-ck-attention
