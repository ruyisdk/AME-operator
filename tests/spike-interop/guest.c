#include "tail-operators.h"
#include "operators.h"
#include "bf16-tail.h"
#include "dataset.h"

unsigned int meta[16] __attribute__ ((section (".case_header"), aligned (4)))
  = { [5] = CASE_ID };

int
guest (void)
{
#if defined(SCALAR)
  for (unsigned i = 0; i < ROWS; ++i)
    for (unsigned j = 0; j < COLS; ++j)
      {
        int c = 0;
        for (unsigned k = 0; k < DEPTH; ++k)
          c += lhs[i * DEPTH + k] * rhs[k * COLS + j];
        output.data[i * COLS + j] = (unsigned) c;
      }
#elif defined(GEOMETRY)
  unsigned long n, bytes;
  asm volatile ("csrr %0,amerows" : "=r"(n));
  asm volatile ("csrr %0,amenlenb" : "=r"(bytes));
  meta[3] = n;
  meta[4] = bytes;
  return n != TILE || bytes != ROW_BYTES;
#elif defined(SHORT)
  asm volatile ("mzero acc0\n\tmsa.st.e32 acc0,(%0),%1\n\tfence rw,rw"
                :: "r"(output.data), "r"((long) TILE) : "memory");
#elif defined(LONG)
  /* In a partial descriptor, zero row and column counts select a full tile. */
  asm volatile ("mla.pst.e32 acc0,(%0),%2\n\tmsa.st.e32 acc0,(%1),%2\n\tfence rw,rw"
                :: "r"(src_words), "r"(output.data), "r"((long) TILE) : "memory");
#elif defined(FULL)
# if VECTOR
  static unsigned scratch[TILE * TILE];
  return amept_gemv_i8 (lhs, rhs, output.data, scratch, TILE * TILE, ROWS, DEPTH);
# else
  return amept_gemm_i8 (lhs, rhs, output.data, ROWS, COLS, DEPTH);
# endif
#else
# if VECTOR
  return KERNEL (lhs, rhs, output.data, ROWS, DEPTH);
# else
  return KERNEL (lhs, rhs, output.data, ROWS, COLS, DEPTH);
# endif
#endif
  return 0;
}
