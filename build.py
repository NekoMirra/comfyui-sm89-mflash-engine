import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CSRC = ROOT / "csrc"
BUILD = ROOT / "build"
OUT_DLL = ROOT / "sm89_ptx_ops.dll"
RUST_DIR = ROOT / "rust_runtime"
RUST_OUT_DLL = ROOT / "sm89_rust_runtime.dll"

SOURCES = [
    CSRC / "ptx_sage2pp_attn.cu",
    CSRC / "ptx_gemm.cu",
    CSRC / "ptx_dit_fused.cu",
    CSRC / "ptx_vae_fused.cu",
    CSRC / "ptx_vae_conv.cu",
]


def find_cuda_root() -> Path:
    env_cuda = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
    if env_cuda and (Path(env_cuda) / "bin" / "nvcc.exe").exists():
        return Path(env_cuda)
    nvcc_in_path = shutil.which("nvcc")
    if nvcc_in_path:
        return Path(nvcc_in_path).resolve().parent.parent
    tk_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if tk_root.is_dir():
        versions = sorted([p for p in tk_root.iterdir() if p.is_dir()], reverse=True)
        for v in versions:
            if (v / "bin" / "nvcc.exe").exists():
                return v
    raise FileNotFoundError("nvcc.exe not found. Install CUDA Toolkit (12.4+/13.0) or set CUDA_PATH.")


def find_msvc_root() -> Path:
    env_vc = os.environ.get("VCToolsInstallDir")
    if env_vc and (Path(env_vc) / "bin" / "Hostx64" / "x64" / "cl.exe").exists():
        return Path(env_vc)

    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.exists():
        p = subprocess.run(
            [str(vswhere), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
            capture_output=True, text=True,
        )
        vs_path = Path(p.stdout.strip())
        if vs_path.is_dir():
            msvc_base = vs_path / "VC" / "Tools" / "MSVC"
            if msvc_base.is_dir():
                for v in sorted(msvc_base.iterdir(), reverse=True):
                    if (v / "bin" / "Hostx64" / "x64" / "cl.exe").exists():
                        return v

    for edition in ("BuildTools", "Community", "Professional", "Enterprise"):
        for base in (Path(r"C:\Program Files\Microsoft Visual Studio\2022"), Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022")):
            msvc_base = base / edition / "VC" / "Tools" / "MSVC"
            if msvc_base.is_dir():
                for v in sorted(msvc_base.iterdir(), reverse=True):
                    if (v / "bin" / "Hostx64" / "x64" / "cl.exe").exists():
                        return v

    raise FileNotFoundError("MSVC Hostx64/x64 cl.exe not found. Install Visual Studio 2022 C++ Build Tools.")


def build_msvc_env(cuda_root: Path) -> dict[str, str]:
    msvc_root = find_msvc_root()
    winkits = Path(os.environ.get("WindowsSdkDir", r"C:\Program Files (x86)\Windows Kits\10"))
    inc_root = winkits / "Include"
    sdk_versions = sorted([p.name for p in inc_root.iterdir() if p.is_dir() and p.name.startswith("10.")], reverse=True)
    if not sdk_versions:
        raise FileNotFoundError(f"Windows 10/11 SDK not found under {inc_root}")
    sdk_ver = sdk_versions[0]

    msvc_bin = msvc_root / "bin" / "Hostx64" / "x64"
    sdk_bin = winkits / "bin" / sdk_ver / "x64"
    inc_dirs = [
        msvc_root / "include",
        winkits / "Include" / sdk_ver / "ucrt",
        winkits / "Include" / sdk_ver / "shared",
        winkits / "Include" / sdk_ver / "um",
        cuda_root / "include",
    ]
    lib_dirs = [
        msvc_root / "lib" / "x64",
        winkits / "Lib" / sdk_ver / "ucrt" / "x64",
        winkits / "Lib" / sdk_ver / "um" / "x64",
        cuda_root / "lib" / "x64",
    ]

    return {
        "SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"),
        "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
        "ComSpec": os.environ.get("ComSpec", r"C:\Windows\System32\cmd.exe"),
        "TEMP": os.environ.get("TEMP", r"C:\Windows\Temp"),
        "TMP": os.environ.get("TMP", r"C:\Windows\Temp"),
        "USERPROFILE": os.environ.get("USERPROFILE", r"C:\Users\Default"),
        "PATH": ";".join([
            str(msvc_bin),
            str(sdk_bin),
            str(cuda_root / "bin"),
            r"C:\Windows\System32",
            r"C:\Windows",
        ]),
        "INCLUDE": ";".join(str(p) for p in inc_dirs),
        "LIB": ";".join(str(p) for p in lib_dirs),
        "LIBPATH": ";".join(str(p) for p in lib_dirs),
        "VCINSTALLDIR": str(msvc_root.parent.parent.parent) + "\\",
        "VCToolsInstallDir": str(msvc_root) + "\\",
        "VSCMD_ARG_HOST_ARCH": "x64",
        "VSCMD_ARG_TGT_ARCH": "x64",
    }


def parse_ptxas_report(stderr_text: str) -> list[dict[str, object]]:
    reports: list[dict[str, object]] = []
    cur_func: str | None = None
    for line in stderr_text.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            cur_func = m_fn.group(1)
            continue
        m_stack = re.search(
            r"(\d+) bytes stack frame,\s*(\d+) bytes spill stores,\s*(\d+) bytes spill loads",
            line,
        )
        if m_stack and cur_func is not None:
            reports.append({
                "func": cur_func,
                "stack": int(m_stack.group(1)),
                "spill_stores": int(m_stack.group(2)),
                "spill_loads": int(m_stack.group(3)),
                "regs": None,
                "smem": None,
            })
            continue
        m_regs = re.search(r"Used (\d+) registers(?:,\s*(\d+) bytes smem)?", line)
        if m_regs and cur_func is not None:
            if not reports or reports[-1]["func"] != cur_func:
                reports.append({
                    "func": cur_func,
                    "stack": 0,
                    "spill_stores": 0,
                    "spill_loads": 0,
                    "regs": int(m_regs.group(1)),
                    "smem": int(m_regs.group(2)) if m_regs.group(2) else 0,
                })
            else:
                reports[-1]["regs"] = int(m_regs.group(1))
                reports[-1]["smem"] = int(m_regs.group(2)) if m_regs.group(2) else 0
    return reports


def main() -> int:
    cuda_root = find_cuda_root()
    nvcc = cuda_root / "bin" / "nvcc.exe"

    targets = SOURCES
    if len(sys.argv) > 1:
        wanted = set(sys.argv[1:])
        targets = [s for s in SOURCES if s.name in wanted or s.stem in wanted]
        if not targets:
            print(f"[ERROR] No matching source files: {sys.argv[1:]}", file=sys.stderr)
            return 1

    BUILD.mkdir(parents=True, exist_ok=True)
    env = build_msvc_env(cuda_root)

    objs: list[Path] = []
    all_reports: list[tuple[str, dict[str, object]]] = []
    has_spill = False

    for src in targets:
        obj = BUILD / f"{src.stem}.obj"
        objs.append(obj)
        cmd = [
            str(nvcc),
            "-c",
            str(src),
            "-o",
            str(obj),
            "-allow-unsupported-compiler",
            "-gencode",
            "arch=compute_89,code=sm_89",
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            "-lineinfo",
            "-Xptxas",
            "-v",
            "-Xcompiler",
            "/MD /O2 /EHsc /utf-8",
            f"-I{CSRC}",
        ]
        print(f"[COMPILE] {src.name} ...", flush=True)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="mbcs", errors="replace")
        if proc.stdout:
            print(proc.stdout)
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            return proc.returncode
        for r in parse_ptxas_report(proc.stderr):
            all_reports.append((src.name, r))
            if r["spill_stores"] > 0 or r["spill_loads"] > 0:
                has_spill = True

    if len(targets) == len(SOURCES):
        link_cmd = [
            str(nvcc),
            "--shared",
            "-allow-unsupported-compiler",
            *[str(o) for o in objs],
            "-o",
            str(OUT_DLL),
            "-gencode",
            "arch=compute_89,code=sm_89",
            "-Xcompiler",
            "/MD",
            "-lcudart",
        ]
        print(f"[LINK] -> {OUT_DLL.name}", flush=True)
        proc = subprocess.run(link_cmd, env=env, capture_output=True, text=True, encoding="mbcs", errors="replace")
        if proc.stdout:
            print(proc.stdout)
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            return proc.returncode

    print("\n=== ptxas Register & Local Memory Spill Report (sm_89) ===")
    for fname, r in all_reports:
        tag = "SPILL!" if (r["spill_stores"] > 0 or r["spill_loads"] > 0) else "0-SPILL"
        print(
            f"[{tag}] {fname} :: {r['func']} | regs={r['regs']} | smem={r['smem']}B | "
            f"frame={r['stack']}B | spill_st={r['spill_stores']}B | spill_ld={r['spill_loads']}B"
        )

    if has_spill:
        print("\n[WARNING] Register spill detected!", file=sys.stderr)

    cargo_toml = RUST_DIR / "Cargo.toml"
    if cargo_toml.exists() and len(targets) == len(SOURCES):
        cargo_exe = shutil.which("cargo")
        if not cargo_exe:
            print("[WARNING] cargo not found on PATH; skipping sm89_rust_runtime.dll build.", file=sys.stderr)
            return 0
        print("[RUST] Building sm89_rust_runtime.dll ...", flush=True)
        r_env = os.environ.copy()
        r_env["PATH"] = env["PATH"] + ";" + r_env.get("PATH", "")
        r_env["LIB"] = env["LIB"]
        r_env["INCLUDE"] = env["INCLUDE"]
        rp = subprocess.run(
            [cargo_exe, "build", "--release"],
            cwd=str(RUST_DIR),
            env=r_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if rp.returncode != 0:
            print(rp.stdout)
            print(rp.stderr, file=sys.stderr)
            return rp.returncode
        built_dll = RUST_DIR / "target" / "release" / "sm89_rust_runtime.dll"
        if built_dll.exists():
            shutil.copy2(built_dll, RUST_OUT_DLL)
            print(f"[RUST] -> {RUST_OUT_DLL.name} ({RUST_OUT_DLL.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
