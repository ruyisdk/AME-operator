/* Full-tile INT8 kernels using compiler-managed M/ACC values.  */
#include <riscv_ame_pt.h>
#include "operators.h"
#include "geometry.h"

int
amept_gemm_i8 (const signed char *a, const signed char *b, unsigned int *c,
	       unsigned long rows, unsigned long columns, unsigned long inner)
{
  if (rows == 0 || columns == 0)
    return 0;
  unsigned long nlenb = __riscv_amept_nlenb ();
  unsigned long n = __riscv_amept_rows ();
  if (!amept_valid_geometry (n, nlenb) || rows % n || columns % n || inner % nlenb
      || rows > (~0UL / sizeof (*c)) / columns
      || (inner && (rows > ~0UL / inner || columns > ~0UL / inner)))
    return -1;

  __riscv_amept_raw_fence ();
  for (unsigned long i = 0; i < rows; i += n)
    for (unsigned long j = 0; j < columns; j += n)
      {
	amept_acc_i32_t acc = __riscv_amept_zero_i32 ();
	for (unsigned long k = 0; k < inner; k += nlenb)
	  {
	    amept_m_i8_t lhs = __riscv_amept_load_i8 (a + i * inner + k, inner);
	    amept_m_i8_t rhs = __riscv_amept_load_t_i8 (b + k * columns + j, columns);
	    acc = __riscv_amept_mmacc_i8_i32 (acc, lhs, rhs);
	  }
	__riscv_amept_store_i32 (c + i * columns + j, acc, columns);
      }
  __riscv_amept_raw_fence ();
  return 0;
}

int
amept_gemv_i8 (const signed char *a, const signed char *x, unsigned int *y,
	       unsigned int *scratch, unsigned long scratch_elements,
	       unsigned long rows, unsigned long inner)
{
  if (rows == 0)
    return 0;
  unsigned long nlenb = __riscv_amept_nlenb ();
  unsigned long n = __riscv_amept_rows ();
  if (!amept_valid_geometry (n, nlenb) || rows % n || inner % nlenb
      || n > (~0UL / sizeof (*scratch)) / n || scratch_elements < n * n
      || rows > ~0UL / sizeof (*y) || (inner && rows > ~0UL / inner))
    return -1;

  for (unsigned long i = 0; i < rows; i += n)
    {
      /* Order scalar scratch reads before the next matrix store.  */
      __riscv_amept_raw_fence ();
      amept_acc_i32_t acc = __riscv_amept_zero_i32 ();
      for (unsigned long k = 0; k < inner; k += nlenb)
	{
	  amept_m_i8_t lhs = __riscv_amept_load_i8 (a + i * inner + k, inner);
	  amept_m_i8_t rhs = __riscv_amept_load_i8 (x + k, 0);
	  acc = __riscv_amept_mmacc_i8_i32 (acc, lhs, rhs);
	}
      __riscv_amept_store_i32 (scratch, acc, n);
      __riscv_amept_raw_fence ();
      for (unsigned long r = 0; r < n; ++r)
	y[i + r] = scratch[r * n];
    }
  return 0;
}
