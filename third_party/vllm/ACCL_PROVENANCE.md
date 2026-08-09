# ACCL vLLM snapshot

This directory is a source-only snapshot of the customized vLLM runtime used by
ACCL. It contains local committed head
`2e5d72fa44e29cdae21023d6cd4de03bdba9bfbd` plus the working-tree source changes
present on 2026-08-09. The closest public ancestor is
`0ca39c4f1fc450339f57ceca6bddc2af1abe84a5` in
`https://github.com/T4t4KAU/vllm.git`.

The original editable installation used vLLM distribution
`0.1.dev18192+g173016d22`, PyTorch `2.11.0+cu130`, and CUDA `13.0`. Its
precompiled-extension merge-base is
`173016d2292b74312706908c6ee765d555443aae`. That wheel has aged out of the
public index, so `scripts/setup.sh` defaults to the available public ancestor
`0ca39c4f1fc450339f57ceca6bddc2af1abe84a5`; use source-install mode for strict
source/runtime alignment.

The snapshot includes hard KV leases, TTL retention, lifecycle accounting,
offload integration, and the co-developed scheduler code needed to preserve the
tested runtime state. Compiled `.so` files, build directories, caches, and local
virtual environments are excluded and must be rebuilt on the target server.
