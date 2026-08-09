# Continuum reproduction reference

ACCL's runnable Continuum baseline lives in `offload`. This directory preserves
the small local overlay from the earlier author-code reproduction without
vendoring its build products, virtual environment, model data, or result logs.

Upstream source:

- repository: `https://github.com/Hanchenli/vllm-continuum.git`
- base commit: `316a58794a6ff86b216e579b74fd56ed0c5a911f`
- license: Apache License 2.0

To reconstruct that reference tree, check out the base commit and copy the
contents of `overlay/` over the clone while preserving relative paths. The
overlay records the working-tree files present on 2026-08-09; it has no role in
the default ACCL setup or P4aa-P4ad runners.
