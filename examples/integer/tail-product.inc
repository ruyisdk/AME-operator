/* Instantiated for signed or unsigned RHS; the address and edge rules are identical.  */
static int
TILE_PRODUCT (const signed char *a, const RHS_ELEMENT *b, unsigned int *c,
	      unsigned long rows, unsigned long columns, unsigned long inner,
	      int vector, int update)
{
  if (rows == 0 || columns == 0 || (update && inner == 0))
    return 0;
  unsigned long nlenb = __riscv_amept_nlenb ();
  unsigned long n = __riscv_amept_rows ();
  if (!amept_valid_geometry (n, nlenb) || inner > AMEPT_PARTIAL_LD_MAX
      || columns > AMEPT_PARTIAL_LD_MAX
      || !amept_partial_extent (rows, n) || !amept_partial_extent (columns, n)
      || !amept_partial_extent (inner, nlenb)
      || rows > (~0UL / sizeof (*c)) / columns
      || (inner && (rows > ~0UL / inner || columns > ~0UL / inner)))
    return -1;

  __riscv_amept_raw_fence ();
  for (unsigned long i = 0; i < rows;)
    {
      unsigned long mr = tile_extent (rows - i, n);
      for (unsigned long j = 0; j < columns;)
	{
	  unsigned long nr = tile_extent (columns - j, n);
	  unsigned int *out = c + i * columns + j;
	  amept_acc_i32_t acc;
	  if (update)
	    acc = __riscv_amept_load_partial_acc_i32 (out, columns, mr, nr);
	  else
	    acc = __riscv_amept_zero_i32 ();
	  for (unsigned long k = 0; k < inner;)
	    {
	      unsigned long kr = tile_extent (inner - k, nlenb);
	      amept_m_i8_t lhs = __riscv_amept_load_partial_i8 (
		  a + i * inner + k, inner, mr, kr);
	      RHS_TILE rhs;
	      if (vector)
		rhs = RHS_LOAD (b + k, 0, 1, kr);
	      else
		rhs = RHS_LOAD_T (
		    b + k * columns + j, columns, nr, kr);
	      acc = MAC (acc, lhs, rhs);
	      k += kr;
	    }
	  __riscv_amept_store_partial_i32 (out, acc, columns, mr, nr);
	  j += nr;
	}
      i += mr;
    }
  __riscv_amept_raw_fence ();
  return 0;
}

#undef TILE_PRODUCT
#undef RHS_ELEMENT
#undef RHS_TILE
#undef RHS_LOAD
#undef RHS_LOAD_T
#undef MAC
