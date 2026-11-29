# 1. Activate the venv
source /home/rob2/Documents/development/comfyui_flu2_strix_halo/.comfyui/bin/activate

# 2. Set ROCm runtime flags for APU memory
export HSA_ENABLE_SDMA=0   # MANDATORY: kernel-hang guard under GTT pressure on UMA
export HSA_XNACK=1         # MANDATORY: correct memory-fault semantics for GTT pagesNARG=1

# 3. Launch ComfyUI
cd /home/rob2/Documents/development/comfyui_flu2_strix_halo/ComfyUI
python main.py --highvram --disable-smart-memory --enable-manager

