# Security Policy

## Supported Versions

Security fixes are applied to the latest published release line of **RimGui**:

| Version | Supported |
| --- | --- |
| `0.1.1` | Yes |
| `0.1.0` | No (upgrade to `0.1.1`) |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues or pull requests.

Instead, report them privately using GitHub Security Advisories:

- [Report a vulnerability on GitHub](https://github.com/v3nn7/rimgui/security/advisories/new)

When submitting a report, please include as much of the following as possible:

- Affected crate(s) and version(s) (e.g. `rimgui`, `rimgui-c`, `rimgui-wgpu`, `rimgui-winit`, `rimgui-ttf`).
- A clear description of the vulnerability and its potential impact.
- Steps to reproduce, minimal reproducer code, or a proof of concept.
- Environment details (OS, Rust toolchain version, target architecture, GPU/backend if relevant).

## Scope Notes

While the core `rimgui` crate is pure safe Rust with zero external dependencies, please pay special attention to reporting issues in:

- **`rimgui-c`**: FFI boundaries, pointer/slice handling, and lifetime assumptions.
- **`rimgui-ttf`**: Parsing or rasterizing untrusted TrueType font data.
- **`rimgui-winit` / `rimgui-wgpu`**: INI persistence file handling, texture/buffer bounds, and GPU/WebGL2 resource handling.
- **Core `rimgui`**: Denials of service (panics, unbounded memory growth, or integer overflows) reachable via untrusted UI labels, layout inputs, or font metrics.

## Response Process

- Maintainers aim to acknowledge private reports within **7 days**.
- Validated vulnerabilities will be triaged, fixed on a private branch/advisory where appropriate, and released with a patch version.
- Once a fix is published, credit will be given to the reporter in the advisory and `CHANGELOG.md` (unless anonymity is requested).

Thank you for helping keep RimGui and its users safe.
