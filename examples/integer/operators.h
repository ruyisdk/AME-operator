#ifndef AMEPT_INTEGER_OPERATORS_H
#define AMEPT_INTEGER_OPERATORS_H

#ifdef __cplusplus
extern "C" {
#endif

int amept_gemm_i8 (const signed char *, const signed char *, unsigned int *,
		   unsigned long, unsigned long, unsigned long);
int amept_gemv_i8 (const signed char *, const signed char *, unsigned int *,
		   unsigned int *, unsigned long, unsigned long,
		   unsigned long);

#ifdef __cplusplus
}
#endif
#endif
