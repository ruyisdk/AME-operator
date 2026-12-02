  .section .text.init,"ax",@progbits
  .balign 4
  .globl _start
_start:
  la sp, stack_top
  la t0, trap
  csrw mtvec,t0
  la t1, begin_signature
  li t2, 0x414d4550
  sw t2, 0(t1)
  li t2, 0x02002000           /* TS and FS to Initial, not legacy AME MS. */
  csrs mstatus,t2
  call guest
  la t1, begin_signature
  sw a0,8(t1)
  li t2,1                    /* Normal return, independent of kernel status. */
  sw t2,4(t1)
  snez t2,a0
  slli t2,t2,1
  ori t2,t2,1
  j finish

  .balign 4
trap:
  la t1, begin_signature
  li t2,2
  sw t2,4(t1)
  .macro save_csr csr, ofs
    csrr t0,\csr
    sw t0,\ofs(t1)
#if __riscv_xlen == 64
    srli t0,t0,32
    sw t0,\ofs+4(t1)
#endif
  .endm
  save_csr mcause,24
  save_csr mepc,32
  save_csr mtval,40
  li t2,5                    /* HTIF exit code 2: target exception. */
finish:
  fence rw,rw
  la t0, tohost
  sw zero,4(t0)
  sw t2,0(t0)
1: j 1b

  .section .tohost,"aw",@progbits
  .balign 64
  .globl tohost
tohost: .dword 0
  .balign 64
  .globl fromhost
fromhost: .dword 0
