# runtime/gfx/vk/device

Device and submits of the Vulkan back end: instance and capabilities, VMA, command recording on its own thread,
submits and fences, present.

| File | What it is |
|---|---|
| `vk.h`, `vk_backend.c` | Internal header and back end: ties memory, textures, submits and present together |
| `vk_device.c`, `vk_caps.c`, `vk_vma.cpp` | Instance, device, VMA (the only C++), and what the runtime decides from the GPU |
| `vk_defaults.h`, `vk_defaults.c` | Memory caps with nothing set, from the player's GPU and RAM (`MKW_SPARSE_MIB`, `MKW_GPU_MEM_LIMIT` on an integrated GPU, `MKW_VK_TEX_POOL_MIN`); pure, checked by `tests/test_defaults.py` |
| `vk_destroy_count.h` | Routes every buffer, view or sampler destruction through `vk_destroy_note`: the draw cache is flushed when a stored set named that handle |
| `vk_rec.h`, `vk_rec.c`, `vk_rec_cmds.c`, `vk_rec_int.h` | Recorder thread: the replay's `vkCmd*` calls are made by another thread in the same order; `vk_rec.c` holds the ring, the thread and the fixed-size commands, `vk_rec_cmds.c` the ones with arrays and the extension ones, and the internal header what they share |
| `vk_rec_reuse.h`, `vk_rec_reuse.c` | `MKW_REUSE`: the command buffer's bound state by slots, capture of a draw's packets and their re-emission to the ring |
| `vk_rec_diff.h`, `vk_rec_diff.c` | `MKW_REC_DIFF=1` (measurement): how much of each submit's resolved commands repeats an earlier one, per packet and per draw span |
| `vk_sync.c` | Submits, fences, timeline semaphore and completion thread |
| `vk_sync_ts.c`, `vk_sync_ts.h` | GPU time of each part of a submit (`MKW_TRACE=perf`), for `vk_sync.c` |
| `vk_fsr.c` | Multi-vendor spatial compute scalers at present time: AMD FSR 1.0 (EASU + RCAS, plus native 1:1 RCAS), NVIDIA NIS, and MAKO Spatial Scaler (`MKW_UPSCALER=fsr\|nis\|mako`) |
| `vk_color.c` | THWOMP: the colour profiles (brightness, contrast, saturation, gamma) on the present, before FSR or the blit (from STS78721's DKB build) |
| `vk_hdr_ui.c` | The F1 menu on an HDR10 swapchain: drawn into an RGBA8 image and blended onto the game's PQ picture at the system's paper white (`runtime/shaders/hdr_ui.frag`; from totk-pc-recomp, MIT) |
| `vk_reflex.c` | THWOMP: all-vendor low-latency coordinator: NVIDIA Reflex (`VK_NV_low_latency2` + Streamline Reflex/PCL with §8.4.4 VRR-ceiling cap), AMD Anti-Lag 2 (`VK_AMD_anti_lag`), and Intel XeLL (`libxell.dll`) |
| `vk_mv.c` | THWOMP: the inputs temporal upscalers and frame generation need that the game never makes: camera motion from the camera block, per-object motion captured via transform feedback, Halton 2,3 camera jitter, pre-HUD colour, and bias-current-colour hint; `MKW_MV_DEBUG` views |
| `vk_dlss.c`, `sl_shim.cpp`, `sl_shim.h` | THWOMP: unified Tier-1 temporal super-resolution, neural rendering, Frame Warp, and Streamline DLSS-G coordinator (`dlss`, `fsr4`, `fsr3`, `xess`, cross-vendor SR + DLSS-G, `sl_shim.cpp` plain-C Streamline API) |
| `vk_fsr4.cpp`, `vk_fsr4.h`, `fsr4_models.cpp`, `fsr4_models.h` | AMD FidelityFX Super Resolution 4.1.2 ML / INT8 Lite & FSR 3.1.6 Vulkan integration (FidelityFX SDK 2.4.0 on Windows; native `.so` / `ffx-vk-linux` bridge on Linux / Steam Deck) |
| `vk_xess.cpp`, `vk_xess.h` | Intel XeSS 2 / 3 Vulkan Super Resolution (`libxess.dll`, Intel Arc XMX & cross-vendor DP4a on Windows; clean stub on Linux) |
| `vk_engine_mv.c`, `vk_engine_mv.h` | Tier-1 engine motion-vector, Reverse-Z depth (`engine_depth_spv`), and upscaled pre-HUD `HUDLessColor` bridge feeding AMD Native Vulkan FSR-FG and Intel XeSS-FG |
| `vk_fsr_fg.cpp`, `vk_fsr_fg.h` | AMD Native Vulkan FSR Frame Generation (`amd_fidelityfx_framegeneration_vk.dll`, FSR 4.0.2 ML FG / FSR 3.1.x FG, 2× interpolation via FidelityFX SDK 2.4.0) |
| `vk_xefg.cpp`, `vk_xefg.h` | Intel XeSS Frame Generation / MFG (`libxess_fg.dll`, 2×–4× via Windows Vulkan→DX12 interop swapchain) and Intel XeLL (`libxell.dll`) |
| `vk_dlssnr.c`, `vk_dlssnr.h` | Opt-in BYO-DLL NVIDIA DLSS 5 Neural Rendering (`MKW_DLSS5`, loads user-supplied `nvngx_dlssnr.dll` beside `mkw.exe` through `_nvngx.dll`) |
| `vk_framegen.c` | Frame generation (`MKW_FRAMEGEN`, `MKW_FRAMEGEN_TYPE=thwomp`): universal optical-flow interpolation on any Vulkan GPU |
| `vk_framewarp.c`, `vk_framewarp.h` | Experimental native pure-Vulkan late depth reprojection (`MKW_FRAMEWARP=1`, strictly off by default): warps the HUD-less scene across all upscalers before compositing pixel-locked UI (`runtime/shaders/framewarp.comp`) |
| `vk_guard.c` | `MKW_GPU_GUARD=1`: stops with `rt_fatal` before submitting what would fault the GPU (an object destroyed or queued for destruction before the last part that names it, a bind skipped by a cache the command buffer does not have, a pushed buffer address of 0); `MKW_GPU_GUARD_TEST=bind\|free` commits one on purpose |
