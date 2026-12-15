#!/usr/bin/env python3
"""Generate a deterministic, host-independent third-party license notice for `dist/`.

Inspects the exact runtime Rust crates linked into `dist/wasm/melatonin_wasm_bg.wasm`
(via `cargo tree --target wasm32-unknown-unknown -p melatonin-wasm -e normal,no-proc-macro`
and `cargo metadata`) plus any runtime JavaScript dependencies in `package.json`, and writes
a complete NOTICE file containing the dependency summary table and full license/copyright texts.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

MIT_TEMPLATE = """\
Copyright (c) {holder}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE."""


def _clean_text(raw: str) -> str:
    lines = [line.rstrip() for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(lines).strip()


def _run(cmd: list[str], env: dict[str, str]) -> str:
    res = subprocess.run(cmd, cwd=ROOT, env=env, check=True, capture_output=True, text=True)
    return res.stdout


def _linked_wasm_crates(env: dict[str, str]) -> set[tuple[str, str]]:
    out = _run(
        [
            "cargo",
            "tree",
            "--target",
            "wasm32-unknown-unknown",
            "-p",
            "melatonin-wasm",
            "-e",
            "normal,no-proc-macro",
            "--prefix",
            "none",
            "--format",
            "{p}",
        ],
        env,
    )
    crates: set[tuple[str, str]] = set()
    for raw_line in out.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.endswith(" (*)"):
            line = line[:-4].strip()
        # Workspace crates include a trailing ` (/abs/path)` suffix; skip them.
        if " (" in line:
            continue
        parts = line.split()
        if len(parts) < 2 or not parts[1].startswith("v"):
            raise RuntimeError(f"Unexpected cargo tree line: {raw_line!r}")
        crates.add((parts[0], parts[1][1:]))
    return crates


def _cargo_metadata_map(env: dict[str, str]) -> dict[tuple[str, str], dict]:
    raw = _run(
        [
            "cargo",
            "metadata",
            "--format-version",
            "1",
            "--filter-platform",
            "wasm32-unknown-unknown",
            "--manifest-path",
            str(ROOT / "crates" / "melatonin-wasm" / "Cargo.toml"),
        ],
        env,
    )
    meta = json.loads(raw)
    out: dict[tuple[str, str], dict] = {}
    for pkg in meta["packages"]:
        if pkg.get("source") is None:
            continue
        out[(pkg["name"], pkg["version"])] = pkg
    return out


def _pick_license_file(files: list[pathlib.Path], spdx_id: str) -> pathlib.Path | None:
    upper = {f.name.upper(): f for f in files}
    key = spdx_id.upper()
    patterns: dict[str, tuple[str, ...]] = {
        "MIT": ("LICENSE-MIT", "LICENSE.MIT", "LICENSE-MIT.MD", "LICENSE-MIT.TXT", "LICENCE-MIT"),
        "APACHE-2.0": (
            "LICENSE-APACHE",
            "LICENSE.APACHE",
            "LICENSE-APACHE-2.0",
            "LICENSE-APACHE.MD",
            "LICENSE-APACHE.TXT",
        ),
        "ZLIB": ("LICENSE-ZLIB", "LICENSE.ZLIB", "LICENSE-ZLIB.MD", "LICENSE-ZLIB.TXT"),
        "BSD-2-CLAUSE": ("LICENSE-BSD", "LICENSE-BSD-2-CLAUSE", "LICENSE.BSD"),
        "BSD-3-CLAUSE": ("LICENSE-BSD", "LICENSE-BSD-3-CLAUSE", "LICENSE.BSD"),
        "UNICODE-3.0": ("LICENSE-UNICODE", "LICENSE.UNICODE", "LICENSE-UNICODE.TXT"),
        "UNLICENSE": ("UNLICENSE", "LICENSE-UNLICENSE"),
    }
    for candidate in patterns.get(key, ()):
        if candidate in upper:
            return upper[candidate]
    for generic in ("LICENSE", "LICENSE.TXT", "LICENSE.MD", "LICENCE", "COPYING"):
        if generic in upper:
            return upper[generic]
    return None


def _select_spdx_terms(expr: str) -> list[str]:
    """Resolve an SPDX expression into the concrete license ID(s) elected for binary distribution."""
    # Split top-level AND clauses (e.g. `(MIT OR Apache-2.0) AND Unicode-3.0`).
    clauses = [c.strip().strip("()") for c in re.split(r"\s+AND\s+", expr.strip())]
    elected: list[str] = []
    preference = ["MIT", "Apache-2.0", "Zlib", "BSD-2-Clause", "BSD-3-Clause", "Unicode-3.0", "Unlicense"]
    for clause in clauses:
        options = [o.strip().strip("()") for o in re.split(r"\s+OR\s+|/", clause) if o.strip()]
        chosen = None
        for pref in preference:
            for opt in options:
                if opt.lower() == pref.lower():
                    chosen = pref
                    break
            if chosen:
                break
        if chosen is None:
            chosen = options[0]
        if chosen not in elected:
            elected.append(chosen)
    return elected


def _collect_crate_licenses(pkg: dict) -> list[tuple[str, str]]:
    """Return list of `(spdx_id, license_text)` pairs required for this crate."""
    expr = pkg.get("license")
    if not expr:
        raise RuntimeError(
            f"Crate {pkg['name']} {pkg['version']} has no SPDX license field in Cargo.toml"
        )
    crate_dir = pathlib.Path(pkg["manifest_path"]).parent
    cand_files = sorted(
        f
        for f in crate_dir.iterdir()
        if f.is_file()
        and any(
            f.name.upper().startswith(prefix)
            for prefix in ("LICENSE", "LICENCE", "COPYING", "UNLICENSE")
        )
    )
    notice_files = sorted(
        f for f in crate_dir.iterdir() if f.is_file() and f.name.upper().startswith("NOTICE")
    )

    elected = _select_spdx_terms(expr)
    results: list[tuple[str, str]] = []
    for spdx in elected:
        lf = _pick_license_file(cand_files, spdx)
        if lf is not None:
            text = _clean_text(lf.read_text(encoding="utf-8", errors="replace"))
        elif spdx == "MIT":
            authors = pkg.get("authors") or [f"The {pkg['name']} contributors"]
            text = MIT_TEMPLATE.format(holder=", ".join(authors))
        else:
            raise RuntimeError(
                f"Crate {pkg['name']} {pkg['version']} ({expr}) missing license file for {spdx} in {crate_dir}"
            )
        results.append((spdx, text))
        if spdx == "Apache-2.0":
            for nf in notice_files:
                results.append(("Apache-2.0 NOTICE", _clean_text(nf.read_text(encoding="utf-8", errors="replace"))))
    return results


def _collect_js_runtime_deps() -> list[dict]:
    pkg_json = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
    deps = pkg_json.get("dependencies") or {}
    out: list[dict] = []
    for name in sorted(deps):
        mod_dir = ROOT / "node_modules" / name
        mod_pkg_path = mod_dir / "package.json"
        if not mod_pkg_path.exists():
            raise RuntimeError(
                f"Runtime JS dependency '{name}' listed in package.json is not installed in node_modules/"
            )
        mod_pkg = json.loads(mod_pkg_path.read_text(encoding="utf-8"))
        lic_files = sorted(
            f
            for f in mod_dir.iterdir()
            if f.is_file()
            and any(f.name.upper().startswith(p) for p in ("LICENSE", "LICENCE", "COPYING", "NOTICE"))
        )
        if not lic_files:
            raise RuntimeError(f"Runtime JS dependency '{name}' has no LICENSE file in {mod_dir}")
        out.append(
            {
                "name": name,
                "version": mod_pkg.get("version", deps[name]),
                "license": mod_pkg.get("license", "UNKNOWN"),
                "repository": _format_js_repo(mod_pkg.get("repository")),
                "texts": [(f.name, _clean_text(f.read_text(encoding="utf-8", errors="replace"))) for f in lic_files],
            }
        )
    return out


def _format_js_repo(repo: object) -> str:
    if isinstance(repo, str):
        return repo
    if isinstance(repo, dict) and isinstance(repo.get("url"), str):
        return repo["url"]
    return ""


def generate_notice() -> str:
    env = os.environ.copy()
    env.setdefault("CARGO_HOME", str(ROOT / ".cargo-home"))

    linked = _linked_wasm_crates(env)
    meta_map = _cargo_metadata_map(env)

    missing = sorted(linked - set(meta_map.keys()))
    if missing:
        raise RuntimeError(f"Crates from cargo tree missing in cargo metadata: {missing}")

    crates = sorted((meta_map[k] for k in linked), key=lambda p: (p["name"], p["version"]))
    js_deps = _collect_js_runtime_deps()

    pkg_json = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
    pkg_version = pkg_json["version"]

    lines: list[str] = [
        "THIRD-PARTY SOFTWARE NOTICES AND INFORMATION",
        "============================================",
        "",
        f"This package (@stdlogits/melatonin v{pkg_version}, licensed under MIT) distributes a",
        "compiled WebAssembly binary (`dist/wasm/melatonin_wasm_bg.wasm`) and TypeScript/JS",
        "bindings (`dist/*.js`).",
        "",
        "This notice is generated automatically by `scripts/gen_third_party_notice.py` during",
        "`scripts/build_wasm.sh` and verified by `scripts/check_wasm_dist.sh`.",
        "",
        "--------------------------------------------------------------------------------",
        "1. JavaScript / TypeScript Runtime Dependencies",
        "--------------------------------------------------------------------------------",
        "",
    ]

    if not js_deps:
        lines.extend(
            [
                "None. `@stdlogits/melatonin` has zero runtime JavaScript/TypeScript dependencies",
                "in `package.json`; all code in `dist/*.js` is first-party MIT code or generated",
                "wasm-bindgen glue.",
                "",
            ]
        )
    else:
        for dep in js_deps:
            repo_suffix = f" — {dep['repository']}" if dep["repository"] else ""
            lines.append(f"- {dep['name']} {dep['version']} ({dep['license']}){repo_suffix}")
        lines.append("")

    lines.extend(
        [
            "--------------------------------------------------------------------------------",
            f"2. Rust Crates Bundled in dist/wasm/melatonin_wasm_bg.wasm ({len(crates)} crates + Rust std)",
            "--------------------------------------------------------------------------------",
            "",
            "The following third-party Rust crates are linked into the WebAssembly binary",
            "(normal wasm32-unknown-unknown dependencies, excluding host-only proc-macros and",
            "build/dev dependencies):",
            "",
        ]
    )

    # Summary table
    for pkg in crates:
        repo = pkg.get("repository") or pkg.get("homepage") or ""
        repo_suffix = f"  {repo}" if repo else ""
        lines.append(f"- {pkg['name']} {pkg['version']} ({pkg['license']}){repo_suffix}")
    lines.append("- Rust standard library (core, alloc, std) (MIT OR Apache-2.0)  https://github.com/rust-lang/rust")
    lines.append("")

    # Group full license texts verbatim (deduplicating byte-identical texts while preserving every
    # distinct copyright notice).
    grouped: dict[tuple[str, str], list[str]] = {}
    for pkg in crates:
        label = f"{pkg['name']} {pkg['version']}"
        for spdx, text in _collect_crate_licenses(pkg):
            grouped.setdefault((spdx, text), []).append(label)

    # Add Rust standard library MIT notice.
    rust_std_text = MIT_TEMPLATE.format(holder="The Rust Project Developers")
    grouped.setdefault(("MIT", rust_std_text), []).append("Rust standard library (core, alloc, std)")

    # Add any runtime JS dependency texts.
    for dep in js_deps:
        label = f"{dep['name']} {dep['version']} (npm)"
        for fname, text in dep["texts"]:
            grouped.setdefault((f"npm:{fname}", text), []).append(label)

    lines.extend(
        [
            "--------------------------------------------------------------------------------",
            "3. Third-Party License Texts",
            "--------------------------------------------------------------------------------",
            "",
        ]
    )

    # Deterministic ordering: sort groups by (first crate label, spdx id)
    ordered_groups = sorted(grouped.items(), key=lambda kv: (kv[1][0], kv[0][0]))
    for (spdx, text), members in ordered_groups:
        lines.append("=" * 80)
        lines.append(f"License: {spdx}")
        lines.append("Applies to:")
        for m in members:
            lines.append(f"  - {m}")
        lines.append("-" * 80)
        lines.append(text)
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    out_path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist" / "NOTICE"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    content = generate_notice()
    out_path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
