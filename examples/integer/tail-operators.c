/* INT8 kernels with zero-padded edge tiles and bounded stores.  */
#include <riscv_ame_pt.h>
#include "tail-operators.h"
#include "geometry.h"

static unsigned long
tile_extent (unsigned long remaining, unsigned long capacity)
{
  return remaining < capacity ? remaining : capacity;
}

#define TILE_PRODUCT tile_product
#define RHS_ELEMENT signed char
#define RHS_TILE amept_m_i8_t
#define RHS_LOAD __riscv_amept_load_partial_i8
#define RHS_LOAD_T __riscv_amept_load_t_partial_i8
#define MAC __riscv_amept_mmacc_i8_i32
#include "tail-product.inc"

#define TILE_PRODUCT tile_product_i8_u8
#define RHS_ELEMENT unsigned char
#define RHS_TILE amept_m_u8_t
#define RHS_LOAD __riscv_amept_load_partial_u8
#define RHS_LOAD_T __riscv_amept_load_t_partial_u8
#define MAC __riscv_amept_mmacc_i8_u8_i32
#include "tail-product.inc"

int
amept_gemm_i8_tail (const signed char *a, const signed char *b, unsigned int *c,
		    unsigned long rows, unsigned long columns, unsigned long inner)
{
  return tile_product (a, b, c, rows, columns, inner, 0, 0);
}

int
amept_gemm_i8_tail_update (const signed char *a, const signed char *b, unsigned int *c,
			   unsigned long rows, unsigned long columns, unsigned long inner)
{
  return tile_product (a, b, c, rows, columns, inner, 0, 1);
}

int
amept_gemv_i8_tail (const signed char *a, const signed char *x, unsigned int *y,
		    unsigned long rows, unsigned long inner)
{
  return tile_product (a, x, y, rows, 1, inner, 1, 0);
}

int
amept_gemv_i8_tail_update (const signed char *a, const signed char *x, unsigned int *y,
			   unsigned long rows, unsigned long inner)
{
  return tile_product (a, x, y, rows, 1, inner, 1, 1);
}

int
amept_gemm_i8_u8_tail_update (const signed char *a, const unsigned char *b, unsigned int *c,
			      unsigned long rows, unsigned long columns, unsigned long inner)
{
  return tile_product_i8_u8 (a, b, c, rows, columns, inner, 0, 1);
}

int
amept_gemv_i8_u8_tail_update (const signed char *a, const unsigned char *x, unsigned int *y,
			      unsigned long rows, unsigned long inner)
{
  return tile_product_i8_u8 (a, x, y, rows, 1, inner, 1, 1);
}
