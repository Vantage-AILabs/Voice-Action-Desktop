# Security policy

## Supported versions

The project has no defined security support period or guaranteed response time. Include the exact source commit or installer version when reporting a problem.

## Reporting

Report suspected vulnerabilities privately to the maintainers through an agreed private team channel. Do not put credentials, personal paths, model archives or exploit details in a public issue.

## Trust boundaries

- Use approved apps and dedicated workspace roots. File mutations require confirmation and independent path and postcondition checks.
- Eligible app launch and search may be automated only under separately enabled settings and service gates. Disable automation during initial testing.
- Review tokens are consumed on use and expire. No safety claim is established by verifier confidence alone.
- Treat local model bundles, Python helpers, ZIP archives, dependency wheels and installers as executable or potentially unsafe inputs.
- Do not load unknown model bundles or share local diagnostics without redaction.

## Open release gates

| Issue | Status |
| --- | --- |
| T36 external portable_inference.py executes during loading | Source-level change implemented: repository-controlled helper; regression and real parity tests pending |
| Qwen general setup does not pin the exact upstream revision | Hub revision pinned in source; manual local base integrity and actual tests pending |
| Archive handling, stale paths, cancellation and confirmation negative cases | Native tests pending |
| Exact dependency and binary vulnerability scan | Pending |
| Installer signing and verification | Pending |
| Final secret and privacy scan of actual public tree and commit metadata | Pending |

The candidate pattern scan found no matches for selected common credential formats. This is not a penetration test, entropy scan or guarantee of safety. Review the exact package and its dependencies before distribution.
