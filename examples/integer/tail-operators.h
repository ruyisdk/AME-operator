#ifndef AMEPT_INTEGER_TAIL_OPERATORS_H
#define AMEPT_INTEGER_TAIL_OPERATORS_H

#ifdef __cplusplus
extern "C" {
#endif

int amept_gemm_i8_tail (const signed char *, const signed char *, unsigned int *,
			unsigned long, unsigned long, unsigned long);
int amept_gemv_i8_tail (const signed char *, const signed char *, unsigned int *,
			unsigned long, unsigned long);
int amept_gemm_i8_tail_update (const signed char *, const signed char *, unsigned int *,
			       unsigned long, unsigned long, unsigned long);
int amept_gemv_i8_tail_update (const signed char *, const signed char *, unsigned int *,
			       unsigned long, unsigned long);
int amept_gemm_i8_u8_tail_update (const signed char *, const unsigned char *, unsigned int *,
				  unsigned long, unsigned long, unsigned long);
int amept_gemv_i8_u8_tail_update (const signed char *, const unsigned char *, unsigned int *,
				  unsigned long, unsigned long);

#ifdef __cplusplus
}
#endif
#endif
