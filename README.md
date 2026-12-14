<div align="center">

<img src="runtime/platform/thwomp_icon.png" width="128" alt="MKW-THWOMP icon">

# 🏁 MKW-THWOMP

### Mario Kart World, running natively on Windows, Linux & Steam Deck

*A static recompilation of the Nintendo Switch 2 game, not an emulator.*

[![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11%20%7C%20Linux%20%7C%20Steam%20Deck-0078D6?style=for-the-badge&logo=linux&logoColor=white)](#-requirements)
[![Vulkan](https://img.shields.io/badge/Vulkan-1.3%20%2F%201.4%20Auto-AC162C?style=for-the-badge&logo=vulkan&logoColor=white)](#-under-the-hood)
[![Game version](https://img.shields.io/badge/game-1.0.0%20%7C%201.8.0%20%7C%201.9.0-E60012?style=for-the-badge)](#-quick-start)
[![Release](https://img.shields.io/badge/release-0.3.5-E60012?style=for-the-badge)](https://github.com/STS78721/MKW-THWOMP/releases/tag/0.3.5)
[![Status](https://img.shields.io/badge/status-races%20at%2060%20fps-2ea44f?style=for-the-badge)](#-status)
[![License](https://img.shields.io/badge/license-MIT-blue?style=for-the-badge)](#-credits--licence)

**[Quick start](#-quick-start)** · **[Features](#-highlights)** · **[Status](#-status)** · **[How it works](#-under-the-hood)** · **[Credits](#-credits--licence)**

</div>

---

> [!IMPORTANT]
> **No game files are included.** You need your own legally dumped copy of Mario Kart World (**1.0.0**, **1.8.0**, or
> **1.9.0**): `exefs` and `romfs` (or `.nup`). This repository contains only the recompiler, the runtime and the tools.

> [!NOTE]
> **What's New in `0.3.5`:** Major **frame-time & micro-stutter overhaul** plus a permanent **NVIDIA Special Cup / Shell Cup / Sky-High Sundae crash fix**: adds **piggybacked zero-round-trip async readbacks** (`14–38 ms → 0.094 ms`, `0` sync fallbacks), **coalesced ASTC→BC7 terrain tile batching** (`78×` fewer upload barriers/staging allocations), **parallel replay double-decode elimination** (`0` phantom 85 MiB source images), **GPU-safe Vulkan 1.4 `hostImageCopy` gating** (eliminating `53 GiB` / `13–43 ms` NVIDIA PCIe BAR allocation stalls while preserving full Vulkan 1.4 `maintenance5`/`maintenance6` and iGPU/Steam Deck UMA speedups), **fence-tracked `pool_fini` & range-targeted present drains**, **offline GPL + compute/mesh shader prewarming** (`17.5×` faster boot prewarm), **async coalesced save commits**, **automatic runtime + compile-time NVIDIA `IABS` SPIR-V crash protection** (even for existing `spirv/` caches), and a clear **Very high (4x) Detail Distance** warning in the F1 Graphics menu — delivering locked `60.0 fps` (`58.0–58.8 fps` 1% lows) with 100% `mkwgame.id` ABI compatibility for instant in-place upgrades!

## ✨ Highlights

<table>
<tr>
<td width="50%" valign="top">

### 🚀 Native code & universal SSE4.2 / Auto-AVX2 CPUs
Every ARM64 instruction of the game is translated **ahead of time** into C and compiled on your PC into `mkwgame.dll`. No CPU emulation runs while you play. Shipped `mkw.exe` targets **`x86-64-v2` (SSE4.2)** for older non-AVX2 processors, while setup automatically builds `mkwgame.dll` with `x86-64-v3` (AVX2+FMA) on modern CPUs or `x86-64-v2` on older CPUs (`ST_CPU_ARCH=v2|v3` overrideable).

### 🎨 Native Rust offline shaders & Vulkan 1.4 Fast-Path (`0.3.5`)
- **Automatic Vulkan 1.4 Fast-Path (`1.3` Auto-Fallback):** On Vulkan 1.4 drivers, enables **`maintenance5`** inline shader modules (eliminating `VkShaderModule` churn), **`maintenance6`**, **`pushDescriptor`**, and **`indexTypeUint8`** on all 1.4 GPUs, plus **`hostImageCopy`** direct CPU-to-VRAM tiled uploads on UMA/iGPUs and ReBAR discrete GPUs reporting `identicalMemoryTypeRequirements == VK_TRUE` (eliminating `13–43 ms` PCIe BAR allocation stalls on NVIDIA and non-ReBAR GPUs; disable anytime via `MKW_VK14=0`).
- **Pure-Rust Offline Shaders & Special Cup Protection:** All **11,600+** SM86 shaders — plus all **26** `PhysicalStorageBuffer64` compute-fallback Task/Mesh `.cs.spv` shaders for AMD Radeon & non-mesh-shader GPUs — compile and SSA-optimize to SPIR-V 100% offline via bundled `st-recomp.exe`, with both compile-time and runtime NVIDIA `IABS` guards eliminating Special Cup / Shell Cup `instruction pointer invalid` GPU faults, plus persistent Graphics/Mesh/Compute pipeline prewarming (`--warm-shaders` / `pipeline-extra-keys.bin`).

### 🏎️ Locked 60 fps races & split-screen DLSS-G
NVN 2 reimplemented on **Vulkan 1.4 / 1.3** with device-local memory mirrors, bit-exact `uvec4` UBOs, asynchronous multi-threaded split-screen replay, and GPU-timed reports. Includes FSR, NVIDIA DLSS Super Resolution & Multi-Frame Generation (**2×–6×**, including 2P–4P split-screen), NVIDIA Reflex, HDR10, and automatic AMD Adrenalin `26.11.2` non-sparse terrain fallback.

</td>
<td width="50%" valign="top">

### 🎮 A real PC settings menu
Press **F1** or **Esc** (or **Minus + Plus** on a controller, or the **touchpad** on a PS4 or PS5 controller) for a Switch-2-style menu with a category list:
Screen, Graphics, Game, Sound, Controls, Menu, Advanced and Hacks, in the **SteelTemple** theme (dark with chequered racing bands, the default), **dark (red)** or **light**.

### 📈 Performance overlay
FPS with the **1 % and 0.1 % lows** and the frame time in one pill in the corner, or a full panel with CPU, GPU
and memory.

### 🕹️ Controllers that just work
Xbox, DualSense and Switch 2 controllers (USB and Bluetooth), motion controls, rumble and fully rebindable
buttons and keys. Local multiplayer, LAN play, mods and 20 menu languages.

</td>
</tr>
</table>

## 📊 Status

| Area | State |
|---|---|
| Boot, intro movies, menus | ✅ Working |
| Races and free roam | ✅ Playable, locked 60 fps |
| Automatic Vulkan 1.4 fast-path (`hostImageCopy` upload/readback, `maintenance5/6`) | ✅ Working (`0` validation errors, auto-fallback to Vulkan 1.3) |
| Universal SSE4.2 (`x86-64-v2`) & Auto-AVX2 (`x86-64-v3`) CPU support | ✅ Working |
| Collision, props, lights | ✅ Working |
| Audio (stereo and 5.1) | ✅ Working |
| Controllers, rumble, rebinding, local multiplayer | ✅ Working |
| Online play | ❌ Not supported, by design |

## 🚀 Quick start

### Option A — Prebuilt Windows & Linux / Steam Deck Releases (Recommended)

- **Windows:** Download **`SteelTemple-MKW-THWOMP-0.3.5-Full-Setup-Wizard.exe`** (native MSVC installer) or **`SteelTemple-MKW-THWOMP-0.3.5-Portable-StandAlone.zip`** from the [Releases page](https://github.com/STS78721/MKW-THWOMP/releases/latest). Run `mkw.exe`, open **Game files**, select your legal *Mario Kart World* (`1.0.0`, `1.8.0`, or `1.9.0`) `exefs`+`romfs` folder or `.nup` dump, and click **Set up** (existing installs upgrade in-place via `Update.zip` without recompiling `mkwgame.dll` when staying on the same game dump).
- **Linux & Steam Deck:** Download **`SteelTemple-MKW-THWOMP-0.3.5-x86_64.AppImage`** (built against Steam Runtime 3 Sniper, glibc 2.31), mark it executable (`chmod +x SteelTemple-MKW-THWOMP-0.3.5-x86_64.AppImage`), and launch it directly (Desktop Mode or added as a Non-Steam Game in SteamOS Gaming Mode).

### Option B — Build from Source (Windows)

```bat
uv run tools/build/windeps.py
uv run tools/build/build.py --dist --runtime-only --target windows
uv run tools/build/dist.py --target windows
```

This assembles the player folder in `build\dist\windows` (`mkw.exe`, DLLs, and `setup/` including `st-recomp.exe`). Run `mkw.exe` to set up and play, or run setup via CLI:

```bat
setup\python\python.exe -I setup\src\tools\prepare\prepare.py --source D:\path\to\your\dump --game . --romfs link
```

## 🖥️ Requirements

| | Minimum | Recommended |
|---|---|---|
| OS | Windows 10 64-bit / Linux x86-64 (glibc 2.31+) | Windows 11 / SteamOS (Steam Deck) or modern Linux |
| CPU | x86-64 with SSE4.2 (`x86-64-v2`; older Core / Xeon / FX supported) | 8 cores or more with AVX2 (`x86-64-v3`, auto-enabled) |
| GPU | Vulkan 1.3, 8 GB VRAM | Vulkan 1.4-capable NVIDIA RTX 40/50 or AMD RX 7000/9000, 12 GB VRAM or more |
| RAM | 16 GB | 32 GB |
| Disk | ~30 GB free during setup | NVMe SSD |

## ⚙️ Settings

Press **F1** / **Esc** in game. Everything is saved to `mkw.ini` next to `mkw.exe`, and any setting can also be set
as an environment variable with the `MKW_` prefix (for example `MKW_MENU_THEME=dark` or `MKW_VK14=0` to force Vulkan 1.3).

## 🔧 Under the hood

```mermaid
flowchart LR
    A["Your dump (exefs + romfs / .nup)"] --> B["recomp/ (ARM64 -> C lifter)"]
    B --> C["Generated C"]
    C --> D["zig cc (Auto x86-64-v2 / v3)"]
    D --> G["mkwgame.dll"]
    A --> F["st-recomp.exe (Pure-Rust SM86 -> SSA SPIR-V)"]
    E["runtime/ (NVN 2 on Vulkan 1.4 / 1.3 Auto, Switch 2 services, F1 menu)"] --> H["mkw.exe"]
    G --> H
    F --> H
```

- **CPU:** the game's ARM64 code is lifted to C ahead of time ([recomp/](recomp/README.md)) and compiled natively for the player's CPU (`x86-64-v2` SSE4.2 or `x86-64-v3` AVX2+FMA automatically). The runtime (`mkw.exe`, built on `x86-64-v2`) provides the kernel, the SDK by function name, file system, audio and input ([runtime/](runtime/README.md)).
- **GPU:** the Switch 2's NVN 2 graphics API is reimplemented on **Vulkan 1.4 / 1.3**, automatically enabling **`hostImageCopy`** direct CPU-to-VRAM tiled uploads and zero-submit VRAM-to-CPU readbacks, **`maintenance5`** inline shader modules, and **`maintenance6`** on Vulkan 1.4 drivers (cleanly falling back to Vulkan 1.3), alongside mesh shaders, sparse textures (with automatic non-sparse fallback on affected AMD drivers), indirect draws, and GPU-driven culling.
- **Shaders:** all 11,604 SM86 shader programs (including all 26 `PhysicalStorageBuffer64` compute-fallback Task/Mesh `.cs.spv` shaders for AMD and non-mesh-shader GPUs) are compiled and SSA-optimized directly to SPIR-V offline in ~6.5 seconds by the bundled native Rust `st-recomp.exe` compiler (with [sm86/](sm86/README.md) retained as reference).

Developer documentation: [AGENTS.md](AGENTS.md), [CONTRIBUTING.md](CONTRIBUTING.md), [docs/](docs/README.md) and the
README in every folder.

| Folder | Contents |
|---|---|
| [recomp/](recomp/README.md) | The generator: AArch64 → C |
| [runtime/](runtime/README.md) | Kernel, memory, SDK replacements, NVN 2 over Vulkan 1.4/1.3, audio, input, menus and the start screen |
| [sm86/](sm86/README.md) | The shader translator: SM86 SASS → GLSL → SPIR-V |
| [i18n/](i18n/README.md) | The menu, start screen and setup texts in every language (gettext `.po`) |
| [tools/](tools/README.md) | Analysis, setup, build, the installer, game runs and diagnostics |
| [tests/](tests/README.md) | Tests without the game or a GPU |
| [docs/](docs/README.md) | Research, sources and performance |
| `.github/` | CI, release, issue and pull request templates |

At the root: `pyproject.toml` and `uv.lock` (the Python environment of the tools), `.gitignore`, `LICENSE`,
`CONTRIBUTING.md`, `CHANGELOG.md` (each release's notes, THWOMP's first) and `AGENTS.md`.

## 🙏 Credits & licence

Part of the SteelTemple recomp family alongside **[SkywardTears](https://github.com/STS78721/SkywardTears)**, **[WildWinds](https://github.com/STS78721/WildWinds)**, **[YATMB](https://github.com/STS78721/YATMB)**, **[MTF-ShadowRacket](https://github.com/STS78721/MTF-ShadowRacket)**, **[SlowSeparation](https://github.com/STS78721/SlowSeparation)**, **[OOT-MASTERSWORD](https://github.com/STS78721/OOT-MASTERSWORD)**, **[dkb-BANANAS](https://github.com/STS78721/dkb-BANANAS)**, **[ORBIT](https://github.com/STS78721/ORBIT)**, **[SUNHOUND](https://github.com/STS78721/SUNHOUND)**, **[SMBWONDERBLOOM](https://github.com/STS78721/SMBWONDERBLOOM)**, **[BYEGUIDE](https://github.com/STS78721/BYEGUIDE)**, **[SteelTempleSanctum](https://github.com/STS78721/SteelTempleSanctum)**, and **[totk-pc-recomp-SteelTempleBuild](https://github.com/STS78721/totk-pc-recomp-SteelTempleBuild)**. Built on **[mkw-recomp](https://github.com/adriadam10/mkw-recomp)** (MIT), with third-party credits in [docs/research.md](docs/research.md#sources) including totk-pc-recomp, SavageWindRecomp, smo-recomp, nvsass-disassembler, DocumentSASS, Dear ImGui, SDL3, and Opus.

This project is licensed under the **MIT License** (see [`LICENSE`](LICENSE)). Code taken from other projects keeps its own licence in the `LICENSE.*` files next to it.

---

<div align="center">

<sub>Mario Kart World is a trademark of Nintendo. This is an unofficial fan project, not affiliated with or endorsed
by Nintendo. Please support the official release.</sub>

</div>
