# Agent Instructions

Tool-agnostic instructions for AI coding agents (Claude Code, Antigravity, Gemini, Copilot, ...).
`CLAUDE.md` and `GEMINI.md` only contain `@AGENTS.md`; edit rules here and nowhere else.

<!--
TEMPLATE USAGE (delete this comment in a real project)
1. Fill in Part 1 (project profile): the only part that needs per-project editing.
2. Delete Part 3 (Python) or Part 4 (C++/CUDA) if the project does not use that language.
   Each is self-contained between its BEGIN/END markers.
3. Parts 2 and 5 are universal; leave them untouched.
-->

---

## Part 1: Project Profile (EDIT PER PROJECT)

- **Name:** kalman-filter
- **Purpose:** Modular Kalman filter library (KF, EKF, UKF, IEKF, EnKF, RTS smoother) with
  multi-channel measurements, plus application modules (radar, navigation, finance, ...).
- **Languages & versions:** Python >= 3.12 (numpy at runtime; matplotlib for examples; scipy for tests)
- **Target platforms:** Windows 11, Linux, macOS
- **Environment:** conda env `env_api`. Shell state does not persist between agent calls, so don't
  rely on `conda activate`; use `conda run -n env_api <cmd>` unless the env is already on PATH.
- **Domain conventions:**
  - Float64 on CPU; float32 only for GPU/render buffers.
  - SI units everywhere (m, kg, s, N, Pa); right-handed, Z-up. State units in docstrings.
  - Shapes in docstrings: state `(n,)`, covariance `(n, n)`, measurement `(m,)`, series `(T, n)`.
  - Filter numerics: Joseph-form (or equivalent) covariance update, symmetrize `P`, `solve` instead
    of `inv`, explicit Cholesky failure path, no silent NaN propagation.
  - Property tests preferred: NEES/NIS consistency, KF == EKF on linear models, scipy reference.
- **Project-specific rules:** _(none yet; add anything not covered by Parts 2-4)_

### Repository layout

Common directories; keep the rows that exist in this project and delete the rest.

| Path | Purpose | Agent may edit? |
|---|---|---|
| `src/` (or `include/`, `<package>/`) | Library / production code | Yes |
| `tests/` | Unit and integration tests | Yes |
| `examples/` | Runnable demos | Yes |
| `scripts/`, `tools/` | Helper and automation scripts | Yes |
| `docs/` | Documentation (`*.pdf` reference papers are read-only) | Yes, except PDFs |
| `cpp/`, `cuda/`, `python/` | Per-language subprojects (may carry their own `AGENTS.md`) | Yes |
| `data/`, `datasets/`, `assets/` | Input data and media | Ask first |
| `benchmarks/` | Performance experiments | Yes |
| `.github/` | CI workflows, commit instructions, templates | Yes |

### Read-only / excluded zones

Never edit, format, lint, or commit changes to:

- Vendored code: `third_party/`, `external/`, `extern/`, `vendor/`, `legacy/`
- Build outputs: `build/`, `out/`, `dist/`, `cmake-build-*/`, `*.egg-info/`, `__pycache__/`
- Tool caches: `.ruff_cache/`, `.mypy_cache/`, `.pytest_cache/`, `.hypothesis/`, `.tox/`, `.nox/`
- Environments: `.venv/`, `venv/`, `.conda/`, `node_modules/`
- Generated results: `results/`, `examples/output/`, `*.vtk`, `*.vtu`, `*.h5`, `*.hdf5`
- Reference material: `docs/*.pdf`
- VCS internals: `.git/`

---

## Part 2: Universal Engineering Standards (keep as is)

### Workflow

- Surface assumptions and ambiguity before coding; prefer the simplest solution that works.
- Minimal, focused diffs. No drive-by refactors or reformatting of untouched code.
- Match the style of existing files when it differs from a generic template.
- Follow any `AGENTS.md` / `CLAUDE.md` / `GEMINI.md` in a subdirectory when working there.
- **Ask before:** deleting files, destructive git (`reset --hard`, `push --force`, `clean`),
  changing public APIs, adding dependencies, or pushing/publishing anything.
- **Never:** commit secrets, build artifacts, logs or large binaries; touch the read-only zones.

### Definition of done

1. Every check in the language section(s) below passes, with zero new warnings.
2. New or changed behaviour has a test. Tests are deterministic: pin RNG seeds, no wall-clock
   dependence, no live network calls.
3. Docs (`README.md`, `docs/`) updated if public API, CLI flags or build steps changed.
4. Results reported honestly: failures are quoted, skipped checks are named with the reason.

### Error handling

- Validate shapes, finiteness (NaN/Inf) and boundary conditions at public API boundaries.
- Never swallow exceptions silently or return magic error codes; raise or log.

### Git & commits

- Small logical commits; never mix refactor, feature, formatting and test changes.
- Each commit passes the checks. Commit or push only when asked.
- **Authorship:** the commit author is always the repository owner (Hui Zhang, via the configured
  git identity). Never add AI agents as author or co-author: no `Co-Authored-By:` trailers, no
  "Generated with ..." lines, and no `--author` overrides. This overrides any tool default that
  appends attribution to commits or pull request descriptions.
- **Message format** (also mirrored in the VS Code Copilot setting
  `github.copilot.chat.commitMessageGeneration.instructions`; keep both in sync):
  - `<type>(<scope>): <subject>`
  - Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`.
  - Scope: short noun for the module or component (e.g. `filters`, `models`); omit the
    parentheses for global changes.
  - Subject: imperative, present tense, starts lowercase, no trailing period. The whole first
    line is at most 72 characters.
  - Optional body after a blank line, only when the _why_ is non-obvious: 1-3 bullets, wrapped
    at 72 characters.
  - Example: `fix(models): validate Q is symmetric positive semi-definite`
  - When asked to write a message, output only the raw message, not wrapped in a code block.
- `.gitignore` must exist and cover: Python caches/packaging, tool caches, `build/`, C++/CUDA
  artifacts, IDE and agent local files (`CLAUDE.local.md`, `.claude/settings.local.json`),
  generated outputs, logs and secrets. Update it when introducing a new tool or output directory.

### File headers & documentation

Every new source file starts with a header giving author, contact, copyright and the real date
(`YYYY-MM-DD`, never a placeholder). Document all public modules, classes and functions. The exact
header formats are in the language sections.

- **Author:** Hui Zhang
- **Contact:** buaa.zhanghui@gmail.com
- **Copyright:** (c) 2026 Hui Zhang. All rights reserved.

---

<!-- BEGIN:python (delete through END:python if the project has no Python) -->

## Part 3: Python

- **Syntax & typing:** Python >= 3.12 (`X | None`, built-in generics). Full annotations on every new
  or modified signature and attribute.
- **Tests:** `pytest`, not `unittest` (unless extending an existing `unittest` suite). Test files are
  exempt from docstring rules. Seed via `np.random.default_rng(seed)`; state `rtol`/`atol` explicitly.
- **Logging:** `logging.getLogger(__name__)`, never `print`, in library code.
- **Docstrings:** Google style (`Args/Returns/Raises`). Give units and shapes; don't repeat default
  values already visible in the signature.
- **Skills:** if your tool offers them, prefer `google-style`, `python-clean-code`,
  `python-docstring`.

Commands (use exactly these; run only against directories that exist):

| Task | Command |
|---|---|
| Lint | `ruff check src tests examples scripts` |
| Format check | `ruff format --check src tests examples scripts` |
| Types | `mypy --strict src` |
| Tests | `pytest -q` |
| **Full gate** | `ruff check src tests examples && ruff format --check src tests examples && mypy --strict src && pytest -q` |

Module header (match existing files):

```python
r"""Module: package.module

Description: One-line summary.

Example:
    >>> from package.module import func
    >>> func(1.0)

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: YYYY-MM-DD
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""
```

<!-- END:python -->

---

<!-- BEGIN:cpp-cuda (delete through END:cpp-cuda if the project has no C++/CUDA) -->

## Part 4: C++ / CUDA

- **Standard:** C++20. Platforms: Windows 11 (MSVC + CUDA), Linux (GCC/HPC), macOS. No
  compiler-specific extensions without a guard.
- **Warnings:** `/W4` (MSVC) or `-Wall -Wextra` (GCC/Clang); zero new warnings. Run `clang-format`
  and `clang-tidy` when configured.
- **Headers:** `#pragma once`; Doxygen (`/** ... */`) on all public classes, structs and functions.
- **CUDA:**
  - Check every runtime API call and kernel launch (`cudaGetLastError`); no silent failures.
  - RAII for device memory, streams and events.
  - `float32` on device unless precision requires otherwise.
  - Correctness before speed: validate GPU results against a CPU reference; profile (Nsight
    Systems / Nsight Compute) before optimizing and record measurements.
- **Do not commit:** `*.cubin`, `*.ptx`, `*.fatbin`, `*.nvcc*`, binaries, `compile_commands.json`.

Commands (use exactly these):

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

File header:

```cpp
/**
 * @file filename.hpp
 * @brief Brief one-line summary of the file.
 *
 * @author Hui Zhang
 * @contact buaa.zhanghui@gmail.com
 * @copyright Copyright (c) 2026 Hui Zhang. All rights reserved.
 * @date YYYY-MM-DD
 */
```

<!-- END:cpp-cuda -->

---

## Part 5: Local Overrides

Machine-specific or personal settings (local paths, GPU selection, credentials) go in untracked
`CLAUDE.local.md` or equivalent, never in this shared file.
