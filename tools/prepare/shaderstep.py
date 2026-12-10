"""The shaders step of prepare.py: the SM86 spec built here from NVIDIA's nvdisasm, then the game's shaders extracted
from the RomFS and translated to SPIR-V; and the step's key.

Why apart: prepare.py holds the order of the steps and their keys; this step drives its own tools. Not run on its own.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

from machine import Failed, crt_spec, package_dir, run, tool_env

ROOT = Path(__file__).resolve().parents[2]  # the repository, or the package's setup/src


def rust_shader_tool(game: Path | None = None) -> Path | None:
    """Bundled native Rust SM86->SPIR-V compiler (setup/st-recomp.exe), when present."""
    exe_name = "st-recomp.exe" if os.name == "nt" else "st-recomp"
    override = os.environ.get("MKW_ST_RECOMP", "").strip()
    if override and Path(override).is_file():
        return Path(override)
    cands = [ROOT.parent / exe_name]
    if game is not None:
        cands.insert(0, package_dir(game) / exe_name)
    for p in cands:
        if p.is_file():
            return p
    return None


def translator_key(game: Path | None = None) -> str:
    """The shader step's key: hashes the bundled native Rust shader compiler when present, else every Python
    translator/decoder file so updates that change shader output always re-translate cleanly."""
    tool = rust_shader_tool(game)
    if tool is not None:
        h = hashlib.sha256()
        with tool.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return "rust-" + h.hexdigest()[:16]
    h = hashlib.sha256()
    files = sorted((ROOT / "sm86/translate").rglob("*.py")) + sorted((ROOT / "sm86/decode").rglob("*.py"))
    for f in [*files, ROOT / "tools/shaders/extract.py", ROOT / "tools/shaders/translate.py"]:
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def sm86_spec(game: Path, work: Path, cc: list[str]) -> Path:
    """The spec translate.py decodes with: a source checkout's own build/sm86, else built once into <game>/sm86."""
    for spec in (ROOT / "build/sm86/instructions.json", game / "sm86/instructions.json"):
        if spec.is_file():
            return spec
    crt = crt_spec(game, cc)  # spec.py links a DLL too on Windows: without it, zig builds its libc there (issue #2)
    run(spec_command(game, work, cc, crt))
    return game / "sm86/instructions.json"


def spec_command(game: Path, work: Path, cc: list[str], crt: Path | None) -> list[str]:
    """spec.py's command line; the compiler goes as JSON, whose paths may have spaces (issue #29)."""
    return [sys.executable, str(ROOT / "sm86/spec/spec.py"), "--out", str(game / "sm86"), "--cache",
            str(work / "nvidia"), "--cc", json.dumps(cc), *(["--crt", str(crt)] if crt else [])]  # fmt: skip


def shaders(exefs: Path, romfs: Path, game: Path, work: Path, glslc: str, jobs: int, cc: list[str]) -> None:
    tool = rust_shader_tool(game)
    if tool is not None:
        out_dir = game / "spirv"
        out_dir.mkdir(parents=True, exist_ok=True)
        # Purge stale artifacts from older shader pipelines (especially legacy .cs.spv / .cs.glsl / .done / .result)
        # so an in-place upgrade never mixes old compute-form SPIR-V with newly generated .res.json reflection layouts.
        for pattern in ("*.spv", "*.res.json", "*.glsl", "*.done", "*.result", "*.tsv"):
            for old in out_dir.glob(pattern):
                old.unlink(missing_ok=True)
        run(
            [
                str(tool),
                "mkw-shaders",
                "--romfs",
                str(romfs),
                "--exefs",
                str(exefs),
                "--out",
                str(out_dir),
                "--jobs",
                str(jobs),
                "--progress",
            ],
            progress_prefix="progress",
        )
        # Drop any stale pipeline-cache.bin compiled from older shaders so the GPU driver builds compact fresh caches.
        (game / "pipeline-cache.bin").unlink(missing_ok=True)
        return
    spec = sm86_spec(game, work, cc)
    sh = work / "shaders"
    run([sys.executable, str(ROOT / "tools/shaders/extract.py"), "--romfs", str(romfs), "--exefs", str(exefs),
         "--out", str(sh)])  # fmt: skip
    while True:
        try:
            run([sys.executable, str(ROOT / "tools/shaders/translate.py"), "--shaders", str(sh),
                 "--out", str(game / "spirv"), "--glslc", glslc, "--no-validate", "--progress", "--jobs", str(jobs),
                 "--spec", str(spec)], env=tool_env(glslc), progress_prefix="progress")  # fmt: skip
            break
        except Failed as e:
            # A worker that dies (the system ends it when memory runs out) breaks the whole pool (issue #24,
            # BrokenProcessPool). What is translated stays (translate.py resumes); half the workers need half the memory.
            if "BrokenProcessPool" not in str(e) or jobs == 1:
                raise
            jobs = max(1, jobs // 2)
            print(f"shaders: a worker ended abruptly, again with {jobs} workers", file=sys.stderr)
    for p in (game / "spirv").glob("*.glsl"):  # the runtime reads .spv and .res.json; the GLSL only made them
        p.unlink()
