# runtime/third_party

| Folder | What it is |
|---|---|
| `imgui/` | Dear ImGui 1.91.9 (MIT) with its back ends: Vulkan (in-game menu), SDL3 and SDL_Renderer (start screen). One local change, marked `mkw-recomp:` in `imgui_draw.cpp`: word wrap does not break after a dot or comma followed by a digit |
| `nxformat/` | `nx_reader.hpp` from [NXFormat](https://github.com/fab918/nxformat) @ 208b815 (MIT, its `LICENSE` beside it), unchanged: the reader of `.nx` dumps, called from `sdk/fs/nx.cpp` |
| `stb/` | `stb_image.h` v2.30 from [stb](https://github.com/nothings/stb) @ 048d2aa5 (MIT or public domain, its license at the end of the file), unchanged: decodes the GameBanana preview pictures (JPEG, PNG) of the Mods page (`ui/launcher/mods_browse.cpp`) |
| `bc7enc/` | `bc7enc.cpp` from [bc7enc_rdo](https://github.com/richgel999/bc7enc_rdo) @ b9438627 (MIT), unchanged; `bc7enc_c.cpp` calls it from C (`vk_texpre.c`) |
| `streamline/` | THWOMP: the headers of [NVIDIA Streamline](https://github.com/NVIDIA-RTX/Streamline) SDK v2.14.16 (MIT, `LICENSE.txt` beside them), unchanged: DLSS through `sl.interposer.dll`, loaded at run time (`gfx/vk/device/vk_dlss.c`). The DLLs are NVIDIA's and ship beside `mkw.exe` under their own licences |
| `fidelityfx/` | AMD FidelityFX SDK 2.4.0 headers (MIT): Vulkan upscaler (FSR 4.1.2 ML / INT8 Lite / FSR 3.1.6) and native Vulkan Frame Generation (`vk_fsr4.cpp`, `vk_fsr_fg.cpp`); DLLs load at run time |
| `xess/` | Intel XeSS SDK 3.0.2 headers (MIT): Vulkan Super Resolution (`xess_vk.h`), DX12 Frame Generation (`xefg_swapchain_d3d12.h`), and Intel XeLL (`xell_d3d12.h`) (`vk_xess.cpp`, `vk_xefg.cpp`); DLLs load at run time |
