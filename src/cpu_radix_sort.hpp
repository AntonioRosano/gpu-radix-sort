#ifndef CPU_RADIX_SORT_HPP
#define CPU_RADIX_SORT_HPP

#include <stddef.h>
#include <stdint.h>

void radix_sort_serial(size_t nels, uint32_t *h_keys);
void radix_sort_omp(size_t nels, uint32_t *h_keys);
int radix_sort_has_omp(void);
size_t radix_sort_temp_bytes(size_t nels);

#endif
