# Temporary dependency exception

**Pillow 13.0.0 · CVE-2026-137940 · GHSA-rr9w-vmjp-9cg9**

Expires **December 29, 2026**. This exception covers only the installed
Pillow advisory. The December 22 audit reported no fixed version.
The affected ImageMath integer operations can crash a process handling
untrusted images. CodePilot's vector index embeds text and does not perform
these operations. Indirect exposure remains possible. Keep untrusted images
out of image processing workflows.

Keep the finding visible in pip-audit. Recheck for a patched release by
the expiry date, upgrade when available, run the full tests and audit again,
then retire the exception. If unresolved at expiry, require a new review.
The CI scanner reports every finding. The [policy check](scripts/check_audit.py)
allows only this exact package, version and CVE before 00:00 UTC on
December 29, 2026. From that instant this finding fails CI. Other findings,
skipped packages, incomplete scans and the presence of ChromaDB or orjson
fail the check. CI audits the resolved Windows application environment.
It does not scan Docker OS packages or optional training dependencies.
