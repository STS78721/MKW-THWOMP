<div align="center">

<img src="runtime/platform/thwomp_icon.png" width="128" alt="MKW-THWOMP icon">

# 🏁 MKW-THWOMP

### Mario Kart World, running natively on PC

*A static recompilation of the Nintendo Switch 2 game, not an emulator.*

[![Platform](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011%20%7C%20Linux%20%7C%20Steam%20Deck-0078D6?style=for-the-badge&logo=windows&logoColor=white)](#-requirements)
[![Vulkan](https://img.shields.io/badge/Vulkan-1.3%20%2F%201.4%20Auto-AC162C?style=for-the-badge&logo=vulkan&logoColor=white)](#-under-the-hood)
[![Game version](https://img.shields.io/badge/game-1.0.0%20%7C%201.8.0%20%7C%201.9.0-E60012?style=for-the-badge)](#-quick-start)
[![Release](https://img.shields.io/badge/release-0.4.0-E60012?style=for-the-badge)](https://github.com/STS78721/MKW-THWOMP/releases/latest)
[![Status](https://img.shields.io/badge/status-races%20at%2060%20fps-2ea44f?style=for-the-badge)](#-status)
[![License](https://img.shields.io/badge/license-MIT-blue?style=for-the-badge)](#-credits--licence)

**[Quick start](#-quick-start)** · **[Features](#-highlights)** · **[Status](#-status)** · **[How it works](#-under-the-hood)** · **[Credits](#-credits--licence)**

</div>

---

> [!IMPORTANT]
> **No game files are included.** You need your own legally dumped copy of Mario Kart World (**1.0.0**, **1.8.0**, or
> **1.9.0**): `exefs` and `romfs` (or `.nup`). This repository contains only the recompiler, the runtime and the tools.

> [!NOTE]
> **What's New in `0.4.0`:** Complete **All-Vendor Upscaling, Frame Generation, Low Latency & Single-File Shader Pack** overhaul:
> - **Single-file `shader-cache.pack` (`TKSPACK1`):** All 23,000+ compiled SPIR-V binaries pack into one zero-seek archive automatically during setup (`st-recomp` and Python fallback) for fast startup and clean `--warm-shaders` prewarming.
> - **Full Multi-Vendor Upscaling + Unified 6-Preset Resolution Hooks:** Adds **AMD FSR 4.1.2 ML / INT8 Lite & FSR 3.1.6** (FidelityFX SDK 2.4.0 on Windows + Linux/Steam Deck `ffx-vk-linux`), **Intel XeSS 2/3**, **NVIDIA DLSS 4/4.5** (Transformer Gen 2 / Transformer / CNN), **NVIDIA NIS**, **MAKO Spatial Scaler**, **AMD FSR 1.0** (default), **Bilinear**, and **Off (Native)** — all 4 temporal upscalers share unified 6-preset render scaling (`DLAA / Ultra Quality / Quality / Balanced / Performance / Ultra Performance`) fed by MKW's native engine motion vectors, real depth, and pre-HUD colour separation.
> - **Full All-Vendor Frame Generation & Opt-In BYO-DLL DLSS 5 Neural Rendering:** Adds **AMD Native Vulkan FSR Frame Generation** (`2×`, FSR 4.0.2 ML / 3.1.x FG), **Intel XeSS-FG / MFG** (`2×–4×` via DX12 interop + Intel XeLL), **NVIDIA Streamline DLSS-G** (`2×–6×` — now unlocked for cross-vendor SR + DLSS-G pairing too!), **THWOMP Optical-Flow FG** (`2×–4×` on any GPU), and opt-in BYO-DLL **DLSS 5 Neural Rendering** (`MKW_DLSS5`, bring your own `nvngx_dlssnr.dll`).
> - **All-Vendor Low Latency & Display Stability:** Adds **AMD Anti-Lag 2** (`VK_AMD_anti_lag`), **Intel XeLL** (`libxell.dll`), **NVIDIA Reflex** with tear-free **V-Sync (`fifo`) default**, VRR-ceiling Reflex capping and SDR auto-exposure OLED flicker protection, **Experimental Pure-Vulkan Frame Warp** (off by default, works across all upscalers and GPUs), and **3-mode Fullscreen (`Windowed / Fullscreen / Borderless DWM-Safe`)** with automatic Windows 11 virtual-display protection.

## ✨ Highlights

<table>
<tr>
<td width="50%" valign="top">

### 🚀 Native code & universal SSE4.2 / Auto-AVX2 CPUs
Every ARM64 instruction of the game is translated **ahead of time** into C and compiled on your PC into `mkwgame.dll` / `mkwgame.so`. No CPU emulation runs while you play. Shipped `mkw.exe` targets **`x86-64-v2` (SSE4.2)** for older non-AVX2 processors, while setup automatically builds `mkwgame.dll` with `x86-64-v3` (AVX2+FMA) on modern CPUs or `x86-64-v2` on older CPUs (`ST_CPU_ARCH=v2|v3` overrideable).

### 🎨 Native Rust offline shaders, `.pack` archive & Vulkan 1.4
- **Automatic Vulkan 1.4 Fast-Path (`1.3` Auto-Fallback):** Enables **`maintenance5`** inline shader modules, **`maintenance6`**, **`pushDescriptor`**, and **`indexTypeUint8`** on Vulkan 1.4 drivers, plus ReBAR/UMA-guarded **`hostImageCopy`** direct uploads (`MKW_VK14=0` forces Vulkan 1.3).
- **Single-File `shader-cache.pack` (`TKSPACK1`) & Special Cup Protection:** All **11,600+** SM86 shaders — plus all **26** `PhysicalStorageBuffer64` compute-fallback Task/Mesh `.cs.spv` shaders for non-mesh-shader GPUs — compile offline via bundled `st-recomp` and pack into one `shader-cache.pack` archive, with compile-time and runtime NVIDIA `IABS` guards and full `--warm-shaders` GPL prewarming.

### 🏎️ All-Vendor Upscaling, Frame Gen & Low Latency
- **Upscaling:** NVIDIA DLSS 4/4.5, AMD FSR 4.1.2 ML / INT8 Lite & FSR 3.1.6, Intel XeSS 2/3, AMD FSR 1.0 (default), NVIDIA NIS, MAKO Spatial Scaler, Bilinear, and Native Off.
- **Frame Generation:** NVIDIA Streamline DLSS-G (`2×–6×`, including cross-vendor SR + DLSS-G), AMD Native Vulkan FSR-FG (`2×`), Intel XeSS-FG / MFG (`2×–4×`), and universal THWOMP Optical-Flow FG (`2×–4×`), all fed MKW's native engine motion vectors, depth, and HUD-less separation.
- **Low Latency & Neural:** NVIDIA Reflex (`VK_NV_low_latency2` / Streamline PCL with VRR-ceiling cap), AMD Anti-Lag 2 (`VK_AMD_anti_lag`), Intel XeLL, Experimental Frame Warp (opt-in), and opt-in BYO-DLL DLSS 5 Neural Rendering.

</td>
<td width="50%" valign="top">

### 🎮 A real PC settings menu
Press **F1** or **Esc** (or **Minus + Plus** on a controller, or the **touchpad** on a PS4 or PS5 controller) for a Switch-2-style menu with Screen, Graphics, Advanced Graphics, Game, Sound, Controls, Menu, Advanced, and Hacks tabs, in the **SteelTemple** theme (default), **Dark**, or **Light**.

### 🖥️ Tear-free V-Sync, HDR10 & DWM-Safe Borderless
Starts cleanly on tear-free **V-Sync (`fifo`)** at `1080p` Windowed with 3 display modes (**Windowed**, **Fullscreen**, and **Borderless (DWM-Safe)**) plus automatic Windows 11 indirect/virtual display protection, HDR10 output, and OLED VRR flicker guards.

### 📈 Performance overlay & controllers
FPS with **1% and 0.1% lows**, active frame-gen real/displayed FPS, and a full telemetry panel with CPU, GPU, VRAM, and active scaler readouts. Plug-and-play Xbox, DualSense, and Switch 2 controllers (USB & Bluetooth), motion controls, rumble, full rebinding, local multiplayer, LAN play, mods, and 20 menu languages.

</td>
</tr>
</table>

## 📊 Status

| Area | State |
|---|---|
| Boot, intro movies, menus | ✅ Working |
| Races and free roam | ✅ Playable, locked 60 fps |
| All-vendor upscaling (DLSS 4/4.5, FSR 4/3.1, XeSS 2/3, FSR 1, NIS, MAKO) | ✅ Working |
| All-vendor Frame Gen (DLSS-G 2×–6×, AMD FSR-FG 2×, Intel XeSS-FG 2×–4×, THWOMP FG) | ✅ Working |
| Single-file `shader-cache.pack` (`TKSPACK1`) & `--warm-shaders` GPL prewarm | ✅ Working |
| Automatic Vulkan 1.4 fast-path (`maintenance5/6`, ReBAR/UMA `hostImageCopy`) | ✅ Working (`0` validation errors, auto-fallback to Vulkan 1.3) |
| Universal SSE4.2 (`x86-64-v2`) & Auto-AVX2 (`x86-64-v3`) CPU support | ✅ Working |
| Collision, props, lights, audio (stereo & 5.1), controllers, local multiplayer | ✅ Working |
| Online play | ❌ Not supported, by design |

## 🚀 Quick start

### Option A — Prebuilt Windows & Linux / Steam Deck Releases (Recommended)

- **Windows:** Download **`SteelTemple-MKW-THWOMP-0.4.0-Full-Setup-Wizard.exe`** (native MSVC installer) or **`SteelTemple-MKW-THWOMP-0.4.0-Portable-StandAlone.zip`** from the [Releases page](https://github.com/STS78721/MKW-THWOMP/releases/latest). Run `mkw.exe`, open **Game files**, select your legal *Mario Kart World* (`1.0.0`, `1.8.0`, or `1.9.0`) `exefs`+`romfs` folder or `.nup` dump, and click **Set up** (all 11,600+ shaders compile offline and pack into `spirv/shader-cache.pack` automatically; existing installs upgrade in-place via `SteelTemple-MKW-THWOMP-0.4.0-Update.zip` without recompiling `mkwgame.dll`).
- **Linux & Steam Deck:** Download **`SteelTemple-MKW-THWOMP-0.4.0-x86_64.AppImage`** (built against Steam Runtime 3 Sniper, glibc 2.31), mark it executable (`chmod +x SteelTemple-MKW-THWOMP-0.4.0-x86_64.AppImage`), and launch directly in Desktop Mode or as a Non-Steam Game in SteamOS Gaming Mode.

### Option B — Build from Source (Windows)

```bat
uv run tools/build/windeps.py
uv run tools/build/build.py --dist --runtime-only --target windows
uv run tools/build/dist.py --target windows
```

This assembles the player folder in `build\dist\windows` (`mkw.exe`, vendor upscaling/FG DLLs, and `setup/` including `st-recomp.exe`). Run `mkw.exe` to set up and play, or run setup via CLI:

```bat
setup\python\python.exe -I setup\src\tools\prepare\prepare.py --source D:\path\to\your\dump --game . --romfs link
```

## 🖥️ Requirements

| | Minimum | Recommended |
|---|---|---|
| OS | Windows 10 64-bit / Linux (SteamOS 3+) | Windows 11 / SteamOS 3+ |
| CPU | x86-64 with SSE4.2 (`x86-64-v2`; older Core / Xeon / FX supported) | 8 cores or more with AVX2 (`x86-64-v3`, auto-enabled) |
| GPU | Vulkan 1.3, 8 GB VRAM | Vulkan 1.4-capable NVIDIA RTX 40/50, AMD RX 7000/9000, or Intel Arc |
| RAM | 16 GB | 32 GB |
| Disk | ~30 GB free during setup | NVMe SSD |

## ⚙️ Settings

Press **F1** / **Esc** in game. Everything is saved to `mkw.ini` next to `mkw.exe`, and any setting can also be set
as an environment variable with the `MKW_` prefix (for example `MKW_UPSCALER=fsr4`, `MKW_FRAMEGEN_TYPE=fsr`, or `MKW_VK14=0` to force Vulkan 1.3).

## 🔧 Under the hood

```mermaid
flowchart LR
    A["Your dump (exefs + romfs / .nup)"] --> B["recomp/ (ARM64 -> C lifter)"]
    B --> C["Generated C"]
    C --> D["zig cc (Auto x86-64-v2 / v3)"]
    D --> G["mkwgame.dll / .so"]
    A --> F["st-recomp (Pure-Rust SM86 -> shader-cache.pack)"]
    E["runtime/ (NVN 2 on Vulkan 1.4 / 1.3, All-Vendor SR/FG/Latency, F1 menu)"] --> H["mkw"]
    G --> H
    F --> H
```

- **CPU:** the game's ARM64 code is lifted to C ahead of time and compiled natively for your CPU (`x86-64-v2` SSE4.2 or `x86-64-v3` AVX2+FMA automatically). The runtime (`mkw`, built on `x86-64-v2`) provides the kernel, Switch 2 services, file system, audio, and input.
- **GPU:** NVN 2 is reimplemented on **Vulkan 1.4 / 1.3** with automatic `maintenance5`/`maintenance6`, `pushDescriptor`, ReBAR/UMA-guarded `hostImageCopy`, mesh shaders, sparse textures, indirect draws, GPU-driven culling, and Tier-1 native engine motion vectors / depth / HUD-less extraction driving all temporal upscalers, frame generators, and optional neural rendering.
- **Shaders:** all 11,600+ SM86 shader programs (including all 26 `PhysicalStorageBuffer64` compute-fallback Task/Mesh `.cs.spv` shaders for AMD and non-mesh-shader GPUs) compile offline via native Rust `st-recomp` into a single `spirv/shader-cache.pack` (`TKSPACK1`) archive.

## 🙏 Credits & licence

Part of the SteelTemple recomp family alongside **[SkywardTears](https://github.com/STS78721/SkywardTears)**, **[WildWinds](https://github.com/STS78721/WildWinds)**, **[YATMB](https://github.com/STS78721/YATMB)**, **[MTF-ShadowRacket](https://github.com/STS78721/MTF-ShadowRacket)**, **[SlowSeparation](https://github.com/STS78721/SlowSeparation)**, **[OOT-MASTERSWORD](https://github.com/STS78721/OOT-MASTERSWORD)**, **[dkb-BANANAS](https://github.com/STS78721/dkb-BANANAS)**, **[ORBIT](https://github.com/STS78721/ORBIT)**, **[SUNHOUND](https://github.com/STS78721/SUNHOUND)**, **[SMBWONDERBLOOM](https://github.com/STS78721/SMBWONDERBLOOM)**, **[BYEGUIDE](https://github.com/STS78721/BYEGUIDE)**, **[SteelTempleSanctum](https://github.com/STS78721/SteelTempleSanctum)**, and **[totk-pc-recomp-SteelTempleBuild](https://github.com/STS78721/totk-pc-recomp-SteelTempleBuild)**.

Built on **SteelTemple-RS** (`st-recomp`, `st-sm86-spirv`, `st-launcher`), **[mkw-recomp](https://github.com/adriadam10/mkw-recomp)** (MIT), **SDL3**, **Dear ImGui**, **Vulkan Memory Allocator (VMA)**, **NVIDIA Streamline SDK**, **AMD FidelityFX SDK 2.4.0** (FSR 4 / 3.1 / FSR-FG & `ffx-vk-linux`), **Intel XeSS SDK 3.0.2** (XeSS / XeSS-FG / XeLL), **MAKO Spatial Scaler**, **libopus**, **libvpx**, **zstd**, **bc7enc_rdo**, **NXFormat**, and **stb**.

Licensed under the **MIT License** (see [`LICENSE`](LICENSE)); permissive and third-party notices are preserved in the `LICENSE.*` files alongside their components and in `licenses/`.

---

<div align="center">

<sub>Mario Kart World is a trademark of Nintendo. This is an unofficial fan project, not affiliated with or endorsed
by Nintendo. Please support the official release.</sub>

</div>
