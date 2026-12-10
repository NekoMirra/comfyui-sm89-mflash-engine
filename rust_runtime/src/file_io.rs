//! Multi-threaded OS page-cache prefetcher for large safetensors checkpoints.

use std::fs::File;
use std::os::windows::fs::FileExt;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

use crate::cuda::ERR_BAD_ARG;

const CHUNK_BYTES: usize = 4 * 1024 * 1024;
const MAX_THREADS: usize = 16;

/// Parallel read-ahead of a file into the Windows OS cache using `FileExt::seek_read`
/// across `num_threads` workers (zero raw Win32 FFI, safe concurrent handle sharing).
/// Returns 0 on success, negative error code on invalid argument or I/O failure.
pub fn prefetch_file_pages(path_utf8: *const u8, path_len: usize, num_threads: i32) -> i32 {
    if path_utf8.is_null() || path_len == 0 {
        return ERR_BAD_ARG;
    }
    // SAFETY: caller guarantees `path_utf8` points to `path_len` readable bytes.
    let bytes = unsafe { core::slice::from_raw_parts(path_utf8, path_len) };
    let Ok(path_str) = core::str::from_utf8(bytes) else {
        return ERR_BAD_ARG;
    };
    let Ok(file) = File::open(path_str) else {
        return -40;
    };
    let Ok(meta) = file.metadata() else {
        return -41;
    };
    let total_len = meta.len();
    if total_len == 0 {
        return 0;
    }

    let workers = (num_threads.clamp(1, MAX_THREADS as i32) as usize).min(
        ((total_len as usize).saturating_add(CHUNK_BYTES - 1) / CHUNK_BYTES).max(1),
    );
    let next_off = AtomicU64::new(0);
    let first_err = AtomicI32::new(0);

    std::thread::scope(|s| {
        for _ in 0..workers {
            let f_ref = &file;
            let off_ref = &next_off;
            let err_ref = &first_err;
            s.spawn(move || {
                let mut buf = vec![0u8; CHUNK_BYTES];
                loop {
                    if err_ref.load(Ordering::Relaxed) != 0 {
                        break;
                    }
                    let off = off_ref.fetch_add(CHUNK_BYTES as u64, Ordering::Relaxed);
                    if off >= total_len {
                        break;
                    }
                    let want = ((total_len - off) as usize).min(CHUNK_BYTES);
                    let mut done = 0usize;
                    while done < want {
                        match f_ref.seek_read(&mut buf[done..want], off + done as u64) {
                            Ok(0) => break,
                            Ok(n) => done += n,
                            Err(_) => {
                                let _ = err_ref.compare_exchange(
                                    0,
                                    -42,
                                    Ordering::Relaxed,
                                    Ordering::Relaxed,
                                );
                                return;
                            }
                        }
                    }
                    // Prevent optimizer from eliding buffer touch while staying O(1).
                    core::hint::black_box(buf[0]);
                }
            });
        }
    });

    first_err.load(Ordering::Acquire)
}
