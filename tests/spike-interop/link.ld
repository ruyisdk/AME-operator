OUTPUT_ARCH(riscv)
ENTRY(_start)
SECTIONS
{
  . = 0x80000000;
  .text : { *(.text.init) *(.text .text.*) }
  . = ALIGN(0x1000);
  .rodata : { *(.rodata .rodata.* .srodata*) }
  .data : { *(.data .data.* .sdata*) }
  .tohost ALIGN(64) : { KEEP(*(.tohost)) }
  .signature ALIGN(64) : {
    begin_signature = .;
    KEEP(*(.case_header))
    KEEP(*(.case_output))
    end_signature = .;
  }
  .bss : { *(.bss .bss.* .sbss* COMMON) }
  . = ALIGN(16);
  . += 0x10000;
  stack_top = .;
}
