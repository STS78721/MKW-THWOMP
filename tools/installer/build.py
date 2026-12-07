"""Builds MKW-THWOMP's Windows installer: build/installer/MKW-THWOMP-Setup.exe, the player's folder inside it.

What: (1) SDL3 (and zstd for native MSVC builds) as static libraries, built once under build/win/; (2) tools/installer/installer.cpp
with Dear ImGui and its SDL3 / SDL_Renderer back ends (runtime/third_party/imgui), zstd and the MKW icon — compiled natively with
MSVC (cl.exe / link.exe / rc.exe, /MT static CRT, CFG/ASLR/DEP/checksum) on Windows when Visual Studio is available, falling back to
llvm-mingw (build/win/llvm-mingw) on cross-compiles; (3) the payload: every file of build/dist/windows (tools/build/dist.py)
compressed with zstd, appended after the program in installer.cpp's THWOMPV1 format, and the footer (payload offset, magic).
Why: one setup in THWOMP's own look instead of a zip (installer.cpp says what it does), with a clean native Windows PE stub.
How: after `uv run tools/build/windeps.py`, `uv run tools/build/build.py --dist --runtime-only --target windows` and
`uv run tools/build/dist.py --target windows`: `uv run tools/installer/build.py [--level 19]` (Python 3.14: zstd is in
its standard library).
"""

import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from compression import zstd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WIN = ROOT / "build/win"
OUT = ROOT / "build/installer"
DIST = ROOT / "build/dist/windows"
EXE = ".exe" if sys.platform == "win32" else ""
CC = WIN / "llvm-mingw/bin/x86_64-w64-mingw32-clang++"
MAGIC = b"THWOMPV1"
ZSTD_URL = "https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz"


def run(cmd: list[str], **kw) -> None:
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def find_vcvars64() -> Path | None:
    """Locate Visual Studio x64 vcvars64.bat on Windows."""
    if sys.platform != "win32":
        return None
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.exists():
        try:
            out = subprocess.check_output(
                [str(vswhere), "-latest", "-products", "*",
                 "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                 "-property", "installationPath"],
                text=True,
            ).strip()
            if out:
                cand = Path(out) / "VC/Auxiliary/Build/vcvars64.bat"
                if cand.exists():
                    return cand
        except (OSError, subprocess.CalledProcessError):
            pass
    for cand in (
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
    ):
        if cand.exists():
            return cand
    return None


def load_msvc_env() -> dict[str, str] | None:
    vcvars = find_vcvars64()
    if not vcvars:
        return None
    out = subprocess.check_output(f'cmd /c ""{vcvars}" >nul && set"', shell=True, text=True, errors="replace")
    env: dict[str, str] = {}
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            env[k] = v
    return env if env.get("VCToolsInstallDir") or shutil.which("cl.exe", path=env.get("PATH", "")) else None


def sdl_static_mingw() -> Path:
    """SDL3 as libSDL3.a with its headers, built once with llvm-mingw (no libusb: the setup reads no controller)."""
    prefix = WIN / "sdl-static"
    if (prefix / "lib/libSDL3.a").exists():
        return prefix
    src = sorted((WIN / "dl").glob("SDL3-*.tar.gz"))[-1]
    work = WIN / "sdl-static-work"
    with tarfile.open(src) as t:
        t.extractall(work, filter="tar")
    (top,) = [p for p in work.iterdir() if p.is_dir() and p.name.startswith("SDL3-")]
    cc = WIN / "llvm-mingw/bin/x86_64-w64-mingw32-"
    fwd = lambda p: str(p).replace("\\", "/")  # noqa: E731  (CMake: no backslashes)
    run(["cmake", "-S", top, "-B", work / "build", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
         "-DCMAKE_SYSTEM_NAME=Windows", "-DCMAKE_SYSTEM_PROCESSOR=x86_64", f"-DCMAKE_C_COMPILER={fwd(cc)}clang{EXE}",
         f"-DCMAKE_CXX_COMPILER={fwd(cc)}clang++{EXE}", f"-DCMAKE_RC_COMPILER={fwd(cc)}windres{EXE}",
         f"-DCMAKE_INSTALL_PREFIX={fwd(prefix)}", "-DSDL_STATIC=ON", "-DSDL_SHARED=OFF", "-DSDL_TEST_LIBRARY=OFF",
         "-DSDL_TESTS=OFF", "-DSDL_EXAMPLES=OFF", "-DSDL_HIDAPI_LIBUSB=OFF"], stdout=subprocess.DEVNULL)  # fmt: skip
    run(["cmake", "--build", work / "build", "--target", "install"], stdout=subprocess.DEVNULL)
    return prefix


def sdl_static_msvc(env: dict[str, str]) -> Path:
    """SDL3 as SDL3-static.lib (/MT static CRT), built once with MSVC."""
    prefix = WIN / "sdl-static-msvc"
    if (prefix / "lib/SDL3-static.lib").exists():
        return prefix
    src = sorted((WIN / "dl").glob("SDL3-*.tar.gz"))[-1]
    work = WIN / "sdl-static-msvc-work"
    if work.exists():
        shutil.rmtree(work)
    with tarfile.open(src) as t:
        t.extractall(work, filter="tar")
    (top,) = [p for p in work.iterdir() if p.is_dir() and p.name.startswith("SDL3-")]
    fwd = lambda p: str(p).replace("\\", "/")  # noqa: E731
    print("Building static SDL3 with MSVC (/MT)...", flush=True)
    run(["cmake", "-S", top, "-B", work / "build", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
         "-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl",
         "-DCMAKE_POLICY_DEFAULT_CMP0091=NEW", "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded",
         f"-DCMAKE_INSTALL_PREFIX={fwd(prefix)}", "-DSDL_STATIC=ON", "-DSDL_SHARED=OFF", "-DSDL_TEST_LIBRARY=OFF",
         "-DSDL_TESTS=OFF", "-DSDL_EXAMPLES=OFF", "-DSDL_HIDAPI_LIBUSB=OFF"], env=env, stdout=subprocess.DEVNULL)  # fmt: skip
    run(["cmake", "--build", work / "build", "--target", "install"], env=env, stdout=subprocess.DEVNULL)
    return prefix


def zstd_static_msvc(env: dict[str, str]) -> Path:
    """zstd as zstd_static.lib (/MT static CRT), built once with MSVC."""
    prefix = WIN / "zstd-static-msvc"
    if list((prefix / "lib").glob("zstd*.lib")):
        return prefix
    dl_dir = WIN / "dl"
    dl_dir.mkdir(parents=True, exist_ok=True)
    tars = sorted(dl_dir.glob("zstd-*.tar.gz"))
    if tars:
        src = tars[-1]
    else:
        src = dl_dir / "zstd-1.5.7.tar.gz"
        print(f"Downloading {ZSTD_URL}...", flush=True)
        urllib.request.urlretrieve(ZSTD_URL, src)
    work = WIN / "zstd-static-msvc-work"
    if work.exists():
        shutil.rmtree(work)
    with tarfile.open(src) as t:
        t.extractall(work, filter="tar")
    (top,) = [p for p in work.iterdir() if p.is_dir() and p.name.startswith("zstd-")]
    fwd = lambda p: str(p).replace("\\", "/")  # noqa: E731
    print("Building static zstd with MSVC (/MT)...", flush=True)
    run(["cmake", "-S", top / "build/cmake", "-B", work / "build", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
         "-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl",
         "-DCMAKE_POLICY_DEFAULT_CMP0091=NEW", "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded",
         f"-DCMAKE_INSTALL_PREFIX={fwd(prefix)}", "-DZSTD_BUILD_PROGRAMS=OFF", "-DZSTD_BUILD_SHARED=OFF",
         "-DZSTD_BUILD_STATIC=ON", "-DZSTD_BUILD_TESTS=OFF", "-DZSTD_USE_STATIC_RUNTIME=ON"], env=env, stdout=subprocess.DEVNULL)  # fmt: skip
    run(["cmake", "--build", work / "build", "--target", "install"], env=env, stdout=subprocess.DEVNULL)
    return prefix


def write_resources(ver_s: str = "") -> tuple[Path, str]:
    OUT.mkdir(parents=True, exist_ok=True)
    rc = OUT / "setup.rc"
    ico = OUT / "setup.ico"
    ver = ver_s or version()
    m = re.match(r"^v?(\d+)\.(\d+)\.(\d+)([a-z]?)", ver)
    if m:
        nums = [int(m.group(1)), int(m.group(2)), int(m.group(3)),
                (ord(m.group(4)) - ord("a") + 1) if m.group(4) else 0]
    else:
        nums = [int(x) for x in re.findall(r"\d+", ver)[:4]]
        while len(nums) < 4:
            nums.append(0)
    ver_csv = ",".join(str(x) for x in nums[:4])
    run([sys.executable, ROOT / "tools/build/icon.py", ico])
    shutil.copy2(ROOT / "runtime/platform/thwomp_icon.png", OUT / "setup_icon.png")
    shutil.copy2(ROOT / "runtime/ui/fonts/Roboto-Medium.ttf", OUT / "setup_font.ttf")
    rc.write_text(
        '#include <winver.h>\n'
        '1 ICON "setup.ico"\n'
        '1 24 "setup.manifest"\n'
        '101 RCDATA "setup_icon.png"\n'
        '102 RCDATA "setup_font.ttf"\n'
        'VS_VERSION_INFO VERSIONINFO\n'
        f' FILEVERSION {ver_csv}\n'
        f' PRODUCTVERSION {ver_csv}\n'
        ' FILEOS VOS_NT_WINDOWS32\n'
        ' FILETYPE VFT_APP\n'
        'BEGIN\n'
        '  BLOCK "StringFileInfo"\n'
        '  BEGIN\n'
        '    BLOCK "040904B0"\n'
        '    BEGIN\n'
        '      VALUE "CompanyName", "SteelTemple"\n'
        '      VALUE "FileDescription", "SteelTemple MKW-THWOMP Setup Wizard"\n'
        '      VALUE "InternalName", "MKW-THWOMP-Setup"\n'
        '      VALUE "LegalCopyright", "Copyright (c) SteelTemple"\n'
        '      VALUE "OriginalFilename", "SteelTemple-MKW-THWOMP-Setup.exe"\n'
        '      VALUE "ProductName", "Mario Kart World PC (MKW-THWOMP)"\n'
        f'      VALUE "FileVersion", "{ver}"\n'
        f'      VALUE "ProductVersion", "{ver}"\n'
        '    END\n'
        '  END\n'
        '  BLOCK "VarFileInfo"\n'
        '  BEGIN\n'
        '    VALUE "Translation", 0x409, 1200\n'
        '  END\n'
        'END\n',
        encoding="utf-8",
    )
    (OUT / "setup.manifest").write_text(
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">\n'
        '  <trustInfo xmlns="urn:schemas-microsoft-com:asm.v3"><security><requestedPrivileges>'
        '<requestedExecutionLevel level="asInvoker" uiAccess="false"/></requestedPrivileges></security></trustInfo>\n'
        '  <application xmlns="urn:schemas-microsoft-com:asm.v3"><windowsSettings>'
        '<dpiAwareness xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">PerMonitorV2</dpiAwareness>'
        '<activeCodePage xmlns="http://schemas.microsoft.com/SMI/2019/WindowsSettings">UTF-8</activeCodePage>'
        '</windowsSettings></application>\n'
        '  <dependency><dependentAssembly><assemblyIdentity type="win32" name="Microsoft.Windows.Common-Controls" '
        'version="6.0.0.0" processorArchitecture="*" publicKeyToken="6595b64144ccf1df" language="*"/>'
        '</dependentAssembly></dependency>\n</assembly>\n',
        encoding="utf-8",
    )
    return rc, ver


def msvc_tool(env: dict[str, str], name: str) -> str:
    path_val = env.get("PATH") or env.get("Path") or ""
    found = shutil.which(name, path=path_val)
    if not found:
        sys.exit(f"MSVC tool not found in vcvars64 PATH: {name}")
    return found


def update_pe_checksum(path: Path) -> None:
    """Recompute the Windows PE OptionalHeader.CheckSum over the entire file (including overlay)."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    data = bytearray(path.read_bytes())
    if len(data) < 0x100 or data[:2] != b"MZ":
        return
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if pe_off + 0x60 > len(data) or data[pe_off : pe_off + 4] != b"PE\0\0":
        return
    imagehlp = ctypes.WinDLL("imagehlp.dll")
    imagehlp.CheckSumMappedFile.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD)]
    imagehlp.CheckSumMappedFile.restype = ctypes.c_void_p
    buf = (ctypes.c_char * len(data)).from_buffer(data)
    hdr_sum = wintypes.DWORD(0)
    chk_sum = wintypes.DWORD(0)
    if imagehlp.CheckSumMappedFile(buf, len(data), ctypes.byref(hdr_sum), ctypes.byref(chk_sum)):
        # OptionalHeader starts at pe_off + 24; CheckSum field is at offset 64 inside OptionalHeader (both PE32 and PE32+)
        struct.pack_into("<I", data, pe_off + 24 + 64, chk_sum.value)
        path.write_bytes(data)


def compile_stub_msvc(env: dict[str, str], ver_s: str = "") -> Path:
    sdl = sdl_static_msvc(env)
    zstd_dir = zstd_static_msvc(env)
    zstd_lib = sorted((zstd_dir / "lib").glob("zstd*.lib"))[0]
    rc, _ = write_resources(ver_s)
    res = OUT / "setup.res"
    rc_exe = msvc_tool(env, "rc.exe")
    cl_exe = msvc_tool(env, "cl.exe")
    link_exe = msvc_tool(env, "link.exe")
    run([rc_exe, "/nologo", "/fo", str(res), str(rc.name)], cwd=OUT, env=env)
    imgui = ROOT / "runtime/third_party/imgui"
    srcs = [ROOT / "tools/installer/installer.cpp", imgui / "imgui.cpp", imgui / "imgui_draw.cpp",
            imgui / "imgui_tables.cpp", imgui / "imgui_widgets.cpp", imgui / "backends/imgui_impl_sdl3.cpp",
            imgui / "backends/imgui_impl_sdlrenderer3.cpp"]  # fmt: skip
    obj_dir = OUT / "obj-msvc"
    if obj_dir.exists():
        shutil.rmtree(obj_dir)
    obj_dir.mkdir(parents=True, exist_ok=True)
    objs: list[Path] = []
    for s in srcs:
        obj = obj_dir / (s.stem + ".obj")
        run([cl_exe, "/nologo", "/c", "/std:c++20", "/O2", "/MT", "/EHsc", "/utf-8", "/guard:cf",
             "/DUNICODE", "/D_UNICODE", "/D_CRT_SECURE_NO_WARNINGS",
             f"/I{sdl / 'include'}", f"/I{imgui}", f"/I{zstd_dir / 'include'}",
             f"/Fo{obj}", str(s)], env=env)
        objs.append(obj)
    stub = OUT / "setup-stub.exe"
    run([link_exe, "/nologo", "/SUBSYSTEM:WINDOWS", "/RELEASE", "/DYNAMICBASE", "/NXCOMPAT", "/HIGHENTROPYVA",
         "/GUARD:CF", "/OPT:REF", "/OPT:ICF", f"/OUT:{stub}",
         *[str(o) for o in objs], str(res),
         str(sdl / "lib/SDL3-static.lib"), str(zstd_lib),
         "kernel32.lib", "user32.lib", "gdi32.lib", "winmm.lib", "imm32.lib", "ole32.lib", "oleaut32.lib",
         "version.lib", "uuid.lib", "advapi32.lib", "setupapi.lib", "shell32.lib", "cfgmgr32.lib"], env=env)
    return stub


def compile_stub_mingw(ver_s: str = "") -> Path:
    sdl = sdl_static_mingw()
    rc, _ = write_resources(ver_s)
    res = OUT / "setup.res.o"
    run([str(WIN / f"llvm-mingw/bin/x86_64-w64-mingw32-windres{EXE}"), "-O", "coff", "-I", OUT, rc, "-o", res], cwd=OUT)
    imgui = ROOT / "runtime/third_party/imgui"
    stub = OUT / "setup-stub.exe"
    srcs = [ROOT / "tools/installer/installer.cpp", imgui / "imgui.cpp", imgui / "imgui_draw.cpp",
            imgui / "imgui_tables.cpp", imgui / "imgui_widgets.cpp", imgui / "backends/imgui_impl_sdl3.cpp",
            imgui / "backends/imgui_impl_sdlrenderer3.cpp"]  # fmt: skip
    deps = WIN / "deps"
    run([f"{CC}{EXE}", "-std=c++20", "-O2", "-mwindows", "-static", "-DUNICODE",
         f"-I{sdl / 'include'}", f"-I{imgui}", f"-I{deps / 'include'}", *srcs, res, "-o", stub,
         f"-L{sdl / 'lib'}", "-lSDL3", f"{deps / 'lib/libzstd.a'}", "-lsetupapi", "-lwinmm", "-limm32", "-lversion",
         "-lole32", "-loleaut32", "-luuid", "-lgdi32", "-luser32", "-lshell32", "-ladvapi32", "-lcfgmgr32"])  # fmt: skip
    return stub


def version() -> str:
    try:
        return subprocess.run(["git", "describe", "--tags", "--always"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return "dev"


def pack(stub: Path, level: int, ver_s: str) -> Path:
    if not (DIST / f"mkw{EXE or '.exe'}").exists() and not (DIST / "mkw.exe").exists():
        sys.exit(f"{DIST}: no player's folder; run tools/build/dist.py --target windows first")
    files = sorted(p for p in DIST.rglob("*") if p.is_file())
    total = sum(p.stat().st_size for p in files)
    out = OUT / "MKW-THWOMP-Setup.exe"
    body = stub.read_bytes()
    ver = (ver_s or version()).encode()
    with out.open("wb") as f:
        f.write(body)
        offset = f.tell()
        f.write(MAGIC + struct.pack("<IQI", len(files), total, len(ver)) + ver)
        for i, p in enumerate(files):
            rel = p.relative_to(DIST).as_posix().encode()
            data = zstd.compress(p.read_bytes(), level=level)
            f.write(struct.pack("<H", len(rel)) + rel + struct.pack("<QQ", p.stat().st_size, len(data)))
            f.write(data)
            if i % 200 == 0:
                print(f"  {i}/{len(files)} {rel.decode()}", flush=True)
        f.write(struct.pack("<Q", offset) + MAGIC)
    update_pe_checksum(out)
    print(f"{out}: {len(files)} files, {total / 2**20:.0f} MiB in {out.stat().st_size / 2**20:.0f} MiB, version {ver.decode()}")
    return out


def release_zips(ver: str) -> None:
    """The release's two zips in STS78721's naming: SteelTemple-MKW-THWOMP-<ver>-Portable-StandAlone.zip (a new install:
    extract anywhere) and -Update.zip (over an install; the start screen's updater, tools/prepare/update.py, takes this
    one). Both hold the player's folder under one MKW-THWOMP/ folder, as the updater expects."""
    files = sorted(p for p in DIST.rglob("*") if p.is_file())
    for kind in ("Portable-StandAlone", "Update"):
        out = OUT / f"SteelTemple-MKW-THWOMP-{ver}-{kind}.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for f in files:
                z.write(f, "MKW-THWOMP/" + f.relative_to(DIST).as_posix())
        print(f"{out}: {out.stat().st_size / 2**20:.0f} MiB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--level", type=int, default=19, help="zstd level of the payload (default 19)")
    ap.add_argument("--zips", action="store_true", help="also the release zips (Portable-StandAlone, Update)")
    ap.add_argument("--version", default="", help="the release shown by the setup and in Windows' apps (default: git describe)")
    ap.add_argument("--toolchain", choices=("auto", "msvc", "mingw"), default="auto",
                    help="compiler for setup-stub.exe (default: auto -> MSVC on Windows if installed, else llvm-mingw)")
    ap.add_argument("--stub-only", action="store_true", help="only compile setup-stub.exe without packing the full payload")
    a = ap.parse_args()
    msvc_env = load_msvc_env() if a.toolchain in ("auto", "msvc") else None
    if a.toolchain == "msvc" and not msvc_env:
        sys.exit("MSVC toolchain requested but Visual Studio vcvars64.bat was not found")
    if msvc_env:
        print("Compiling setup-stub.exe with native MSVC (/MT + CFG + PE checksum)...", flush=True)
        stub = compile_stub_msvc(msvc_env, a.version)
    else:
        print("Compiling setup-stub.exe with llvm-mingw...", flush=True)
        stub = compile_stub_mingw(a.version)
    print(f"Built stub: {stub} ({stub.stat().st_size:,} bytes)")
    if a.stub_only:
        return
    setup = pack(stub, a.level, a.version)
    if a.version:   # the release's name for it: SteelTemple-MKW-THWOMP-<ver>-Full-Setup-Wizard.exe
        named = OUT / f"SteelTemple-MKW-THWOMP-{a.version}-Full-Setup-Wizard.exe"
        named.write_bytes(setup.read_bytes())
        print(named)
    if a.zips:
        release_zips(a.version or version())


if __name__ == "__main__":
    main()
