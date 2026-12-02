#ifndef AMEPT_EXAMPLE_GEOMETRY_H
#define AMEPT_EXAMPLE_GEOMETRY_H

static int
amept_valid_geometry (unsigned long n, unsigned long row_bytes)
{
  return n >= 4 && n % 4 == 0 && row_bytes >= 8 && row_bytes % 8 == 0
    && (row_bytes == n / 4 || row_bytes == n / 2 || row_bytes == n
        || (n <= ~0UL / 2 && row_bytes == 2 * n));
}

static int __attribute__ ((unused))
amept_partial_extent (unsigned long extent, unsigned long dimension)
{
  unsigned long limit = sizeof (long) == 8 ? 65535 : 255;
  return extent % dimension <= limit;
}

#define AMEPT_PARTIAL_LD_MAX (sizeof (long) == 8 ? 0xffffffffUL : 0xffffUL)
#endif
