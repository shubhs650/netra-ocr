// SPDX-License-Identifier: Apache-2.0

//! Ends with 0 if the CPU can run what is built with `--kernel wide`, for tools/windows-tests.sh. The
//! list in /proc/cpuinfo that bash has on Windows leaves some features out.

mod cpu;

fn main() {
    println!("AVX2: {}, AVX-512 VNNI: {}", cpu::has_avx2(), cpu::has_avx512_vnni());
    std::process::exit(!cpu::has_avx512_vnni() as i32)
}
