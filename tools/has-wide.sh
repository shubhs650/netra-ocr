#!/usr/bin/env bash
# usage: tools/has-wide.sh
#
# Whether this CPU runs the programs for AVX-512 VNNI. Their proof is about CPUs with all of these.
flags=" $(grep -m1 '^flags' /proc/cpuinfo) "
for flag in avx2 bmi1 bmi2 fma avx512f avx512bw avx512cd avx512dq avx512vl avx512vbmi avx512_vbmi2 \
  avx512_vnni avx512_vpopcntdq; do
  [[ $flags == *" $flag "* ]] || exit 1
done
