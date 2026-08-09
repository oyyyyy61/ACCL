# Third-party notices

## vLLM

The customized source under `third_party/vllm` derives from vLLM and retains its
Apache License 2.0 in `third_party/vllm/LICENSE`.

Provenance:

- upstream fork: `https://github.com/T4t4KAU/vllm.git`
- public ancestor: `0ca39c4f1fc450339f57ceca6bddc2af1abe84a5`
- local committed head: `2e5d72fa44e29cdae21023d6cd4de03bdba9bfbd`
- snapshot: committed head plus the ACCL/lease working-tree changes present on
  2026-08-09; generated binaries and local environments are excluded.

## Open Deep Research

The source under `third_party/open_deep_research` is from LangChain's Open Deep
Research repository at commit
`d337ae32ed4ff8f4c6fbe192ba3bf1b2d6610799`. It retains the MIT license in
`third_party/open_deep_research/LICENSE`.

## Continuum reference

The compact reproduction overlay under `third_party/continuum_reference` is
based on `https://github.com/Hanchenli/vllm-continuum.git` at commit
`316a58794a6ff86b216e579b74fd56ed0c5a911f`. It retains the upstream Apache
License 2.0. ACCL's executable baseline implementation is maintained separately
under `offload`.
