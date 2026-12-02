# GEMM and GEMV for explicitly typed RISC-V AME

`ame-pt-dev` implements operators for the [explicitly typed AME draft at a993880](https://github.com/ptomsich/riscv-isa-manual/commit/a993880f02e0b642664c523266d3a3eddc8719ca). For the Ztt v0.6 kernels and their test suite, use [main](https://github.com/ruyisdk/AME-operator/tree/main). The two branches use different instruction encodings and intrinsic headers; rebuild objects and LTO inputs when switching.

| Source | GEMM and GEMV entry points |
| --- | --- |
| [Full-tile INT8](examples/integer/typed-operators.c) | Signed INT8 inputs, 32-bit results. Full-tile GEMV takes a caller-provided scratch tile. |
| [Integer edges](examples/integer/tail-operators.h) | Signed INT8 products, including partial tiles. Write a new result or update an existing accumulator. Signed INT8 by unsigned INT8 has update entry points. |
| [BF16 edges](examples/floating/bf16-tail.h) | BF16 bit patterns in 16-bit storage, accumulated in FP32. Both new-result and update entry points support partial tiles. |

The interfaces take ordinary scalar dimensions and pointers; tile values stay inside the kernels. The kernels compile as C or C++ and export C-linkage functions. They obtain the row count and row byte width from the target.

**Run one operator.** Use the matching [GCC](https://github.com/ruyisdk/riscv-gcc/commit/049d02aadf9374c9bf12c651f8a3fb1191bf6ab0), [Binutils](https://github.com/ruyisdk/riscv-binutils/commit/a691f5baea7a56a54998789033833508837f3802) and [Spike build instructions](docs/BUILD.md). Put the installed `riscv64-amept-elf-*` tools on `PATH`, install Python 3 and `pyelftools`, and set `SPIKE` to the executable built with the matching allocations. From this checkout:

```sh
python3 tests/spike-interop/run.py --spike "$SPIKE" --out out/quick \
  --xlen 64 --tile 4 --ratio 16 --case mixed-gemm-update
```

Expected: `{"native:PASS": 1}`. The test compiles and links a bare-metal ELF, executes that ELF unchanged, and compares its entire output with a scalar reference. The disassembly, Spike trace, signature and `RESULT.json` are under `out/quick`. Use a new output directory for each run. See [validation results and commands](docs/VALIDATION.md) for GEMV, C++ and both XLENs.

The compiler header is `<riscv_ame_pt.h>`. These examples target `xamepte0p4`; the GNU experimental encodings are revision 8 (long `zlmaj=5`, `amenlenb=0xcc1`, `amerows=0xcc2`). The matching model uses `--isa=rv32gc_ztte` or `--isa=rv64gc_ztte`. The name in the simulator and the name in GCC are deliberately different.

The operator sources and harness use the [repository license](LICENSE). The test-model patches include code from Spike; its [license](tests/spike-model/LICENSE.spike) is retained separately.
