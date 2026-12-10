//! Lock-free configuration, O(1) outlier table and atomic counters.
//!
//! All state lives in relaxed/release atomic cells: readers never block and
//! writers never allocate, which keeps every helper usable from inside a CUDA
//! Graph capture path.

use core::sync::atomic::{AtomicI32, AtomicU64, AtomicU8, Ordering};

// ---------------------------------------------------------------------------
// Configuration (5 independent atomic cells)
// ---------------------------------------------------------------------------
static ENABLED: AtomicI32 = AtomicI32::new(1);
static ATTN_MODE: AtomicI32 = AtomicI32::new(1);
static ATTN_MIN_SEQ: AtomicI32 = AtomicI32::new(256);
static VAE_FAST: AtomicI32 = AtomicI32::new(1);
static PREFETCH_LOOKAHEAD: AtomicI32 = AtomicI32::new(1);

pub fn set_config(enabled: i32, attn_mode: i32, attn_min_seq: i32, vae_fast: i32, prefetch_lookahead: i32) {
    ENABLED.store(enabled, Ordering::Relaxed);
    ATTN_MODE.store(attn_mode, Ordering::Relaxed);
    ATTN_MIN_SEQ.store(attn_min_seq, Ordering::Relaxed);
    VAE_FAST.store(vae_fast, Ordering::Relaxed);
    PREFETCH_LOOKAHEAD.store(prefetch_lookahead, Ordering::Relaxed);
}

pub fn enabled() -> i32 {
    ENABLED.load(Ordering::Relaxed)
}

pub fn attn_mode() -> i32 {
    ATTN_MODE.load(Ordering::Relaxed)
}

pub fn attn_min_seq() -> i32 {
    ATTN_MIN_SEQ.load(Ordering::Relaxed)
}

pub fn vae_fast() -> i32 {
    VAE_FAST.load(Ordering::Relaxed)
}

pub fn prefetch_lookahead() -> i32 {
    PREFETCH_LOOKAHEAD.load(Ordering::Relaxed)
}

// ---------------------------------------------------------------------------
// Atomic counters: 32 slots, relaxed, wrap-around
// ---------------------------------------------------------------------------
pub const STAT_SLOTS: usize = 32;

static STATS: [AtomicU64; STAT_SLOTS] = [const { AtomicU64::new(0) }; STAT_SLOTS];

pub fn stat_bump(metric_id: u32, delta: u64) {
    let idx = metric_id as usize;
    if idx < STAT_SLOTS {
        STATS[idx].fetch_add(delta, Ordering::Relaxed);
    }
}

pub fn stat_get(metric_id: u32) -> u64 {
    let idx = metric_id as usize;
    if idx < STAT_SLOTS {
        STATS[idx].load(Ordering::Relaxed)
    } else {
        0
    }
}

pub fn stat_reset() {
    for cell in STATS.iter() {
        cell.store(0, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// O(1) outlier table: open addressing, 3-state cells, no allocation.
//   state 0 = empty, 1 = reserved by an in-flight insert, 2 = ready.
// ---------------------------------------------------------------------------
const OUTLIER_SLOTS: usize = 8192;
const OUTLIER_MASK: usize = OUTLIER_SLOTS - 1;
/// Bounded probe window; linear probing stops early once the window is full.
const MAX_PROBE: usize = 64;

static O_STATE: [AtomicU8; OUTLIER_SLOTS] = [const { AtomicU8::new(0) }; OUTLIER_SLOTS];
static O_KEY: [AtomicU64; OUTLIER_SLOTS] = [const { AtomicU64::new(0) }; OUTLIER_SLOTS];
static O_VAL: [AtomicI32; OUTLIER_SLOTS] = [const { AtomicI32::new(0) }; OUTLIER_SLOTS];

#[inline]
fn hash64(mut x: u64) -> u64 {
    // splitmix64 finalizer: cheap, no allocation, good avalanche for keys that
    // are usually pointers or (shape, layer) tuples.
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// -1 = miss, 0 = known unsafe, 1 = known safe.
pub fn outlier_get(key: u64) -> i32 {
    let mut idx = hash64(key) as usize & OUTLIER_MASK;
    for _ in 0..MAX_PROBE {
        match O_STATE[idx].load(Ordering::Acquire) {
            2 => {
                if O_KEY[idx].load(Ordering::Relaxed) == key {
                    return O_VAL[idx].load(Ordering::Relaxed);
                }
            }
            0 => return -1, // truly empty: linear probe can stop
            _ => {}         // reserved by a concurrent insert, keep probing
        }
        idx = (idx + 1) & OUTLIER_MASK;
    }
    -1
}

/// 0 = stored, negative = table window full (entry dropped, caller keeps its
/// conservative fallback).
pub fn outlier_set(key: u64, safe: i32) -> i32 {
    let mut idx = hash64(key) as usize & OUTLIER_MASK;
    for _ in 0..MAX_PROBE {
        match O_STATE[idx].load(Ordering::Acquire) {
            2 => {
                if O_KEY[idx].load(Ordering::Relaxed) == key {
                    O_VAL[idx].store(safe, Ordering::Relaxed);
                    return 0;
                }
            }
            0 => {
                if O_STATE[idx]
                    .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    O_KEY[idx].store(key, Ordering::Relaxed);
                    O_VAL[idx].store(safe, Ordering::Relaxed);
                    O_STATE[idx].store(2, Ordering::Release);
                    return 0;
                }
                // Lost the cell to a concurrent insert; re-examine it.
                if O_STATE[idx].load(Ordering::Acquire) == 2 && O_KEY[idx].load(Ordering::Relaxed) == key {
                    O_VAL[idx].store(safe, Ordering::Relaxed);
                    return 0;
                }
            }
            _ => {}
        }
        idx = (idx + 1) & OUTLIER_MASK;
    }
    -1
}

pub fn outlier_clear() {
    for idx in 0..OUTLIER_SLOTS {
        O_STATE[idx].store(0, Ordering::Release);
        O_KEY[idx].store(0, Ordering::Relaxed);
        O_VAL[idx].store(0, Ordering::Relaxed);
    }
}
