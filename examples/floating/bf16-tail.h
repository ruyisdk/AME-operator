#ifndef AMEPT_BF16_TAIL_H
#define AMEPT_BF16_TAIL_H

#ifdef __cplusplus
extern "C" {
#endif

int amept_gemm_bf16_tail (const unsigned short *a, const unsigned short *b,
			  float *c, unsigned long m, unsigned long n, unsigned long k);
int amept_gemv_bf16_tail (const unsigned short *a, const unsigned short *x,
			  float *y, unsigned long m, unsigned long k);
int amept_gemm_bf16_tail_update (const unsigned short *a, const unsigned short *b,
				 float *c, unsigned long m, unsigned long n, unsigned long k);
int amept_gemv_bf16_tail_update (const unsigned short *a, const unsigned short *x,
				 float *y, unsigned long m, unsigned long k);

#ifdef __cplusplus
}
#endif
#endif
