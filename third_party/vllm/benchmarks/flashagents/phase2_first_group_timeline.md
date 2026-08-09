# Phase 2 first-group timeline

Formal runs analyzed: 20.

| recorded step | scheduled from replay start (ms) | completed (ms) | scheduled tokens | computed before -> after | queue (ms) | GPU window (ms) | fully inside A window |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5123.879 | 5148.316 | 128.000 | 127.000 -> 255.000 | 0.422 | 24.123 | 20/20 |
| 2 | 7683.403 | 7707.286 | 128.000 | 255.000 -> 383.000 | 0.327 | 23.835 | 20/20 |
| 3 | 10243.452 | 10267.468 | 129.000 | 383.000 -> 513.000 | 0.351 | 23.871 | 0/20 |

## Findings

- Computed tokens monotonic: True.
- Scheduled computed ranges contiguous: True.
- Whole block-table hash stable during each WAITING_INPUT interval: True.
- The old trace records three appended-chunk steps. The initial 128-token static-prefix step is implied by the first WAITING_INPUT event at 127 computed tokens and was not traced by that schema.
- The final step schedules 129 prompt positions: 128 final chunk tokens plus the one deliberately retained tail token.
- The final completion value 513 includes the first sampled decode token; prompt prefill itself ends at position 512. Contiguous scheduled ranges show no repeated prompt prefill.
- Recorded overlap lower bound (the two traced non-final GPU windows): 47.832 ms. The untraced initial static-prefix step would increase this value.
- Whole-table hashes cannot prove that every older block ID remains the prefix after allocation. The new runtime schema adds a retained-prefix hash.

## Final exposed prefill breakdown

- Client-observed exposed interval: 29.188 ms.
- A_done to final-update acknowledgement: 3.105 ms.
- Final scheduler queue: 0.351 ms.
- Final scheduled-to-completed window: 23.871 ms.
- Additive residual: 1.541 ms.

The old client trace uses a monotonic clock while Scheduler events use wall time and has no shared start timestamp. The additive split aligns final enqueue to the client final-update acknowledgement, so message transport and output processing cannot be separated exactly from this dataset.
