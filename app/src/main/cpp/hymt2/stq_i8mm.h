#ifndef STQ_I8MM_H
#define STQ_I8MM_H
#include <stdint.h>
#include <stddef.h>
/* 需要用 isa_get()->i8mm 判定后才能调用，否则本机 A55 会 SIGILL */
void stq_matvec_i8mm_q8(const void *w, const void *act_q8, float *y,
                        uint64_t n_in, uint64_t n_out, uint64_t j0, uint64_t j1);
void stq_i8mm_init(void);
#endif
