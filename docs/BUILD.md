# Build the matching tools

Use separate source, build and installation directories for this draft and Ztt v0.6. The commands below assume a Linux host with Git, GNU Make, a C/C++ compiler, the usual GCC build prerequisites (including GMP, MPFR and MPC), Texinfo, and Python 3 with `pyelftools`. Spike also needs the device tree compiler and its normal host build dependencies.

From the root of the operator checkout:

```sh
OP=$PWD
WORK="$OP/build/draft"
PREFIX="$WORK/install"
TARGET=riscv64-amept-elf
JOBS=4
mkdir -p "$WORK"
git clone -b ame-pt-dev https://github.com/ruyisdk/riscv-binutils.git "$WORK/binutils-src"
git -C "$WORK/binutils-src" checkout --detach a691f5baea7a56a54998789033833508837f3802
git clone -b ame-pt-dev https://github.com/ruyisdk/riscv-gcc.git "$WORK/gcc-src"
git -C "$WORK/gcc-src" checkout --detach 049d02aadf9374c9bf12c651f8a3fb1191bf6ab0

mkdir -p "$WORK/binutils-build" "$WORK/gcc-build"
cd "$WORK/binutils-build"
"$WORK/binutils-src/configure" --target="$TARGET" --prefix="$PREFIX" \
  --disable-nls --disable-werror --disable-gdb --disable-sim --enable-plugins
make -j"$JOBS" all-gas all-binutils all-ld
make install-gas install-binutils install-ld

cd "$WORK/gcc-build"
"$WORK/gcc-src/configure" --target="$TARGET" --prefix="$PREFIX" \
  --with-arch=rv64gc --with-abi=lp64d --enable-languages=c,c++,lto \
  --disable-bootstrap --disable-multilib --without-headers --disable-nls \
  --with-as="$PREFIX/bin/$TARGET-as" --with-ld="$PREFIX/bin/$TARGET-ld"
make configure-gcc
make -C gcc s-riscv-ext.opt
make -j"$JOBS" all-gcc
make install-gcc
export PATH="$PREFIX/bin:$PATH"
cd "$OP"
```

The examples link directly with GNU ld; a target C library, C++ runtime and target OS are not required. The private GCC LTO stream for these commits is 17.16739.

## Spike for unmodified GNU ELFs

Start with [ztt-p-dev at 2231a99](https://github.com/ruyisdk/riscv-isa-sim/commit/2231a99ab3fe8a443408c42a650997b1c5a01078). The first patch connects the draft instructions, ISA configuration and matrix state to Spike. The second selects the GNU assignments for three encoding fields. Neither patch changes the kernels or their numerical reference.

```sh
git clone -b ztt-p-dev https://github.com/ruyisdk/riscv-isa-sim.git "$WORK/spike-src"
git -C "$WORK/spike-src" checkout --detach 2231a99ab3fe8a443408c42a650997b1c5a01078
git -C "$WORK/spike-src" submodule update --init --recursive
git -C "$WORK/spike-src" apply "$OP/tests/spike-model/0001-wire-explicitly-typed-ztt.patch"
git -C "$WORK/spike-src" apply "$OP/tests/spike-model/optional-xamept0p4-allocations.patch"
mkdir -p "$WORK/spike-build"
cd "$WORK/spike-build"
"$WORK/spike-src/configure" --prefix="$WORK/spike-install"
make -j"$JOBS" spike
export SPIKE="$PWD/spike"
cd "$OP"
```

The optional allocations patch is **required for this branch's native ELFs** on the pinned Spike source. A model built only with the wiring patch uses `zlmaj=0` and CSR addresses `0xc24/0xc25`; a matching opcode or CSR name in disassembly does not make those binaries interchangeable. Do not apply these patches to a v0.6 model.
