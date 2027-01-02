# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `main` | Yes |

## Reporting a Vulnerability

Report security vulnerabilities privately via GitHub Security Advisories:
https://github.com/bahira/xeno-arch/security/advisories/new

Please include the affected file path, a minimal reproduction, and expected impact. Do not open public issues for undisclosed vulnerabilities.

## Scope & Invariants

- Clean-room MIT implementation (plus commercial license terms where stated in `LICENSE-COMMERCIAL.md`); no secrets or credentials are committed in this repository.
- Review untrusted model files, `.xeno` artifacts, and inputs before processing them with native C/CUDA loaders or the HTTP server.
- Zero-import WASM32 modules (`native/*.wasm`) must remain free of host imports; Lean 4 certificates (`results/lean4/*.lean`) must keep `0 sorry / 0 axiom`.
