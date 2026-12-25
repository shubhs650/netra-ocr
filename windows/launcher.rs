// SPDX-License-Identifier: Apache-2.0

//! `ocr.exe`: starts windows/ocr.py with the Python that comes with it, and says which engine fits
//! the CPU. `tools/windows.sh` builds it with `rustc`.

use std::ffi::c_void;
use std::path::Path;
use std::process::{Command, exit};

/// What the engine needs, as `-C target-cpu=x86-64-v3` allows the compiler to use it.
fn has_avx2() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("bmi1")
        && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("f16c")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("lzcnt")
        && is_x86_feature_detected!("movbe")
}

/// The same for the engine whose name ends in `-wide`.
fn has_avx512_vnni() -> bool {
    is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512cd")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512vbmi")
        && is_x86_feature_detected!("avx512vnni")
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateJobObjectW(security: *const c_void, name: *const u16) -> *mut c_void;
    fn SetInformationJobObject(
        job: *mut c_void,
        kind: i32,
        limits: *const Limits,
        size: u32,
    ) -> i32;
    fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
    fn GetCurrentProcess() -> *mut c_void;
    fn SetConsoleCtrlHandler(handler: extern "system" fn(u32) -> i32, is_added: i32) -> i32;
    fn SetErrorMode(mode: u32) -> u32;
    fn GetConsoleProcessList(list: *mut u32, count: u32) -> u32;
}

/// `JOBOBJECT_EXTENDED_LIMIT_INFORMATION`, of which only `flags` is used.
#[repr(C)]
struct Limits {
    times: [i64; 2],
    flags: u32,
    rest: [usize; 15],
}

const EXTENDED_LIMITS: i32 = 9;
const KILL_ON_JOB_CLOSE: u32 = 0x2000;
/// No window that says that a program has crashed, and waits for a click.
const NO_WINDOWS: u32 = 1 | 2 | 0x8000;

/// Lets `ocr.py` decide what to do at Ctrl-C and Ctrl-Break, and waits for it.
extern "system" fn leave_to_child(event: u32) -> i32 {
    (event <= 1) as i32
}

/// If this program ends in any way, Windows ends all that it has started.
fn end_together() {
    let limits = Limits { times: [0; 2], flags: KILL_ON_JOB_CLOSE, rest: [0; 15] };
    // SAFETY: the arguments are as Windows describes them. If a call fails, nothing depends on it.
    unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        let size = size_of::<Limits>() as u32;
        if !job.is_null() && SetInformationJobObject(job, EXTENDED_LIMITS, &limits, size) != 0 {
            AssignProcessToJobObject(job, GetCurrentProcess());
        }
        SetConsoleCtrlHandler(leave_to_child, 1);
        SetErrorMode(NO_WINDOWS);
    }
}

/// Ends this program. After a double click, its window would close with it, so this waits until someone
/// has read what it says. A task that Windows starts by itself has a window of its own, too, but also
/// arguments, and must never wait.
fn end(status: i32) -> ! {
    let mut list = [0; 2];
    // SAFETY: the list has room for as many numbers as the second argument says.
    let is_alone = unsafe { GetConsoleProcessList(list.as_mut_ptr(), 2) } == 1;
    if is_alone && std::env::args_os().len() < 2 {
        eprintln!("\nThis program is for a terminal. Press Enter to close it.");
        let _ = std::io::stdin().read_line(&mut String::new());
    }
    exit(status)
}

fn fail(message: &str) -> ! {
    eprintln!("ocr: {message}");
    end(1)
}

fn main() {
    const { assert!(size_of::<Limits>() == 144) };
    if !has_avx2() {
        fail("the engine needs a CPU with AVX2, and this one has none");
    }
    // On the PATH there may be a link to this program.
    let program = std::env::current_exe().unwrap_or_default();
    let program = std::fs::read_link(&program).unwrap_or(program);
    let folder = program.parent().unwrap_or(Path::new("."));
    let engine = if has_avx512_vnni() { "netra-wide.exe" } else { "netra.exe" };
    end_together();
    let mut command = Command::new(folder.join("python").join("python.exe"));
    command.args(["-X", "utf8"]).arg(folder.join("windows").join("ocr.py"));
    command.args(std::env::args_os().skip(1));
    if std::env::var_os("NETRA_ENGINE").is_none() {
        command.env("NETRA_ENGINE", folder.join("engine").join(engine));
    }
    match command.status() {
        Ok(status) => end(status.code().unwrap_or(1)),
        Err(error) => fail(&format!("{} doesn't start: {error}", command.get_program().display())),
    }
}
