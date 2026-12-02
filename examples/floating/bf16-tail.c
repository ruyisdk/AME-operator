#include <riscv_ame_pt.h>
#include "bf16-tail.h"
#include "../integer/geometry.h"

static unsigned long
extent (unsigned long remaining, unsigned long capacity)
{
  return remaining < capacity ? remaining : capacity;
}

static int
gemm_tail (const unsigned short *a, const unsigned short *b, float *c,
	   unsigned long m, unsigned long n, unsigned long k, int update)
{
  if (!m || !n || (update && !k))
    return 0;
  unsigned long tile = __riscv_amept_rows ();
  unsigned long bytes = __riscv_amept_nlenb ();
  unsigned long depth = bytes / 2;
  if (!amept_valid_geometry (tile, bytes)
      || k > AMEPT_PARTIAL_LD_MAX || n > AMEPT_PARTIAL_LD_MAX
      || !amept_partial_extent (m, tile) || !amept_partial_extent (n, tile)
      || !amept_partial_extent (k, depth)
      || m > (~0UL / sizeof (*c)) / n
      || (k && (m > (~0UL / sizeof (*a)) / k || n > (~0UL / sizeof (*b)) / k)))
    return -1;

  __riscv_amept_raw_fence ();
  for (unsigned long i = 0; i < m;)
    {
      unsigned long mr = extent (m - i, tile);
      for (unsigned long j = 0; j < n;)
	{
	  unsigned long nr = extent (n - j, tile);
	  amept_acc_f32_t acc;
	  if (update)
	    acc = __riscv_amept_load_partial_acc_f32 (c + i * n + j, n, mr, nr);
	  else
	    acc = __riscv_amept_zero_f32 ();
	  for (unsigned long h = 0; h < k;)
	    {
	      unsigned long kr = extent (k - h, depth);
	      amept_m_bf16_t lhs = __riscv_amept_load_partial_bf16 (
		  a + i * k + h, k, mr, kr);
	      amept_m_bf16_t rhs;
	      if (n == 1)
		/* Broadcast the vector with LD=0; row count zero selects all rows.  */
		rhs = __riscv_amept_load_partial_bf16 (b + h, 0, 0, kr);
	      else
		rhs = __riscv_amept_load_t_partial_bf16 (b + h * n + j, n, nr, kr);
	      acc = __riscv_amept_mmacc_bf16_f32 (acc, lhs, rhs);
	      h += kr;
	    }
	  __riscv_amept_store_partial_f32 (c + i * n + j, acc, n, mr, nr);
	  j += nr;
	}
      i += mr;
    }
  __riscv_amept_raw_fence ();
  return 0;
}

int
amept_gemm_bf16_tail (const unsigned short *a, const unsigned short *b,
		      float *c, unsigned long m, unsigned long n, unsigned long k)
{
  return gemm_tail (a, b, c, m, n, k, 0);
}

int
amept_gemm_bf16_tail_update (const unsigned short *a, const unsigned short *b,
			     float *c, unsigned long m, unsigned long n, unsigned long k)
{
  return gemm_tail (a, b, c, m, n, k, 1);
}

int
amept_gemv_bf16_tail (const unsigned short *a, const unsigned short *x,
		      float *y, unsigned long m, unsigned long k)
{
  return amept_gemm_bf16_tail (a, x, y, m, 1, k);
}

int
amept_gemv_bf16_tail_update (const unsigned short *a, const unsigned short *x,
			     float *y, unsigned long m, unsigned long k)
{
  return amept_gemm_bf16_tail_update (a, x, y, m, 1, k);
}
