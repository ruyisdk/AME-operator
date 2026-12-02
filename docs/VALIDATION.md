# Native Spike validation

On 2026-12-03, the exported kernels were recompiled for RV32 and RV64 with the [pinned tools](BUILD.md) and run as native bare-metal ELFs, without changing opcode or CSR fields. The C++ rows compile the kernel as C++ and use C and assembly for the guest driver and startup. All runs used `-O2` and 64-bit RLEN; the row count N and the RLEN/N ratio varied.

| Kernel language | N | RLEN/N | Selection (both XLENs) | GEMM | GEMV | Output elements |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| C | 4 | 16 | All six operator paths | 12 | 12 | 430 |
| C++ | 8 | 8 | All six operator paths | 12 | 12 | 1,278 |
| C | 16 | 4 | Mixed INT8 GEMM update; BF16 GEMV update | 2 | 2 | 646 |
| C | 32 | 2 | Mixed INT8 GEMM update; BF16 GEMV update | 2 | 2 | 2,310 |
| **Total** | | | | **28** | **28** | **4,664** |

The six paths are full-tile signed INT8; signed INT8 tails with new or existing output; mixed signed/unsigned INT8 with existing output; and BF16-to-FP32 tails with new or existing output. These are 56 operator executions, not 56 distinct kernels. Scalar and instruction probes are counted separately.

Each operator must complete the guest, execute a traced `mmacc`, match every output word and leave both four-word guard bands intact. As a control, the checker must reject a one-bit change to its reference. The results include negative integer inputs, high-bit unsigned inputs, nonzero old accumulators and partial tiles. The BF16 data are exactly representable finite values; the results do not cover every rounding mode or exceptional value. This is functional simulation, not a hardware timing measurement.

Including scalar and instruction probes, all 80 case ELFs had the same SHA-256 and the same byte-for-byte guest signature as the corresponding frozen validation cases. A separate RV64 mixed GEMM control on a model with the other allocations trapped on the same ELF (`mcause=2`); the runner returned failure.

## Reproduce the four profiles

With the tools from [BUILD.md](BUILD.md), run from the repository root:

```sh
RUN=tests/spike-interop/run.py
python3 "$RUN" --spike "$SPIKE" --out out/n4 --tile 4 --ratio 16
python3 "$RUN" --spike "$SPIKE" --out out/n8 --tile 8 --ratio 8 --language c++
python3 "$RUN" --spike "$SPIKE" --out out/n16 --tile 16 --ratio 4 \
  --case geometry --case mixed-gemm-update --case bf16-gemv-update
python3 "$RUN" --spike "$SPIKE" --out out/n32 --tile 32 --ratio 2 \
  --case geometry --case mixed-gemm-update --case bf16-gemv-update
```

The first two commands each report 30 native and 4 scalar passes. The last two each report 6 native passes. To inspect a case, compare its `expected.json`, `native.signature`, `native.dis` and `native.trace`; `RESULT.json` records the ELF hash, observed instructions and comparison status. An incompatible Spike build, a trap, a wrong output, or a missing completion marker does not count as a pass.
