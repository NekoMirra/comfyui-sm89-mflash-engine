//! MFlashKV-inspired Direct NVMe I/O + Asynchronous Lookahead Pinned Ring Engine.
//!
//! Architecture (adapted from MFlashKV, arXiv:2612.09588, for Windows + SM89 CUDA):
//! 1. OS-bypass 4 KiB-aligned Win32 `FILE_FLAG_NO_BUFFERING` parallel reader pool (8 workers),
//!    each worker maintaining its own per-file Win32 HANDLE and using OVERLAPPED offsets
//!    so large tensor slices are striped across all workers at full NVMe bandwidth (~4.2+ GB/s).
//! 2. Bounded CUDA page-locked cyclic staging ring (`cudaHostAlloc`), naturally 4 KiB aligned
//!    for zero-copy DirectIO -> Pinned RAM -> `cudaMemcpyAsync` (12+ GB/s PCIe 4.0) with zero
//!    host RAM bloat and zero Windows pagefile thrashing.
//! 3. Non-blocking `IoBatch` lookahead prefetch (`mflash_prefetch_batch`) that populates the
//!    pinned ring 1-2 DiT blocks ahead while the GPU executes the current block, with
//!    request deduplication and per-entry CUDA event fences preventing premature overwrite.

use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use crate::cuda::{self, CudaApi, ERR_ALLOC, ERR_BAD_ARG, ERR_NOT_INIT, Event, cu, stream};

const SECTOR: u64 = 4096;
const STRIPE_BYTES: u64 = 2 * 1024 * 1024; // 2 MiB stripes -> high NVMe queue depth across 8 workers
const MAX_WORKERS: usize = 16;

// Win32 constants
const GENERIC_READ: u32 = 0x8000_0000;
const FILE_SHARE_READ: u32 = 0x0000_0001;
const FILE_SHARE_WRITE: u32 = 0x0000_0002;
const FILE_SHARE_DELETE: u32 = 0x0000_0004;
const OPEN_EXISTING: u32 = 3;
const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
const INVALID_HANDLE_VALUE: isize = -1;

#[repr(C)]
struct Overlapped {
    internal: usize,
    internal_high: usize,
    offset: u32,
    offset_high: u32,
    h_event: isize,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    #[link_name = "CreateFileW"]
    fn create_file_w(
        lp_file_name: *const u16,
        dw_desired_access: u32,
        dw_share_mode: u32,
        lp_security_attributes: *const c_void,
        dw_creation_disposition: u32,
        dw_flags_and_attributes: u32,
        h_template_file: isize,
    ) -> isize;

    #[link_name = "ReadFile"]
    fn read_file(
        h_file: isize,
        lp_buffer: *mut c_void,
        n_number_of_bytes_to_read: u32,
        lp_number_of_bytes_read: *mut u32,
        lp_overlapped: *mut Overlapped,
    ) -> i32;

    #[link_name = "GetFileSizeEx"]
    fn get_file_size_ex(h_file: isize, lp_file_size: *mut i64) -> i32;

    #[link_name = "CloseHandle"]
    fn close_handle(h_object: isize) -> i32;
}

fn to_wide_nul(path: &str) -> Vec<u16> {
    let mut v: Vec<u16> = path.encode_utf16().collect();
    v.push(0);
    v
}

fn open_direct_read(wide_path: &[u16]) -> Option<isize> {
    let h = unsafe {
        create_file_w(
            wide_path.as_ptr(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING,
            0,
        )
    };
    if h == INVALID_HANDLE_VALUE || h == 0 {
        None
    } else {
        Some(h)
    }
}

fn read_direct_chunk(handle: isize, file_off: u64, dst: *mut c_void, nbytes: u32, min_valid: u32) -> bool {
    let mut ov = Overlapped {
        internal: 0,
        internal_high: 0,
        offset: (file_off & 0xFFFF_FFFF) as u32,
        offset_high: (file_off >> 32) as u32,
        h_event: 0,
    };
    let mut got: u32 = 0;
    let ok = unsafe { read_file(handle, dst, nbytes, &mut got, &mut ov) };
    ok != 0 && got >= min_valid
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct SliceKey {
    file_id: i32,
    offset: u64,
    size: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EntryState {
    Reserved, // Waiting for evicted H2D events before disk read begins
    Reading,  // Stripes in flight on worker pool
    Ready,    // Data valid in ring buffer
    Failed,   // I/O failed
}

struct RingEntry {
    id: u64,
    key: SliceKey,
    ring_off: usize,
    lead_pad: usize,
    aligned_len: usize,
    state: EntryState,
    pending_stripes: u32,
    failed: bool,
    refcount: u32,
    consumed: bool,
    h2d_events: Vec<usize>, // cudaEvent_t handles recorded by H2D copies reading this entry
}

struct StripeJob {
    entry_id: u64,
    file_id: i32,
    file_off: u64,
    dst_addr: usize,
    nbytes: u32,
    min_valid: u32,
    high_priority: bool,
}

struct FileMeta {
    path_utf8: String,
    wide_path: Vec<u16>,
    file_size: u64,
}

struct EngineInner {
    ring_base: usize,
    ring_cap: usize,
    ring_head: usize,
    next_entry_id: u64,
    entries: HashMap<u64, RingEntry>,
    key_to_id: HashMap<SliceKey, u64>,
    free_events: Vec<usize>,
    files: Vec<FileMeta>,
    path_to_id: HashMap<String, i32>,
    queue_hi: VecDeque<StripeJob>, // Demand-miss reads (highest priority)
    queue_lo: VecDeque<StripeJob>, // Lookahead prefetch reads
    stop: bool,
}

struct MFlashEngine {
    state: Mutex<EngineInner>,
    cv_work: Condvar,  // Wakes worker threads when jobs arrive
    cv_done: Condvar,  // Wakes callers when entries finish reading or refcounts drop
    workers: Mutex<Vec<JoinHandle<()>>>,
}

static ENGINE: Mutex<Option<Arc<MFlashEngine>>> = Mutex::new(None);
static STAT_HITS: AtomicU64 = AtomicU64::new(0);
static STAT_MISSES: AtomicU64 = AtomicU64::new(0);
static STAT_PREFETCH_ENQUEUED: AtomicU64 = AtomicU64::new(0);
static STAT_BYTES_DISK: AtomicU64 = AtomicU64::new(0);
static STAT_BYTES_H2D: AtomicU64 = AtomicU64::new(0);
static STAT_INIT_OK: AtomicBool = AtomicBool::new(false);

fn ranges_overlap(a_start: usize, a_len: usize, b_start: usize, b_len: usize) -> bool {
    a_start < b_start.saturating_add(b_len) && b_start < a_start.saturating_add(a_len)
}

fn alloc_or_pop_event(inner: &mut EngineInner, api: &CudaApi) -> Result<usize, i32> {
    if let Some(ev) = inner.free_events.pop() {
        return Ok(ev);
    }
    let mut ev: Event = ptr::null_mut();
    let rc = unsafe { (api.event_create)(&mut ev, cuda::EVENT_DISABLE_TIMING) };
    if rc != 0 {
        return Err(cu(rc));
    }
    if ev.is_null() {
        return Err(ERR_ALLOC);
    }
    Ok(ev as usize)
}

fn worker_main(eng: Arc<MFlashEngine>) {
    let mut handles: HashMap<i32, isize> = HashMap::new();
    loop {
        let (job, wide_opt) = {
            let mut st = crate::lock(&eng.state);
            let mut picked: Option<(StripeJob, Option<Vec<u16>>)> = None;
            loop {
                if st.stop {
                    break;
                }
                if let Some(j) = st.queue_hi.pop_front().or_else(|| st.queue_lo.pop_front()) {
                    let wide = if handles.contains_key(&j.file_id) {
                        None
                    } else {
                        st.files.get(j.file_id as usize).map(|f| f.wide_path.clone())
                    };
                    picked = Some((j, wide));
                    break;
                }
                st = match eng.cv_work.wait(st) {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
            }
            match picked {
                Some(pair) => pair,
                None => break,
            }
        };

        let h = if let Some(&existing) = handles.get(&job.file_id) {
            Some(existing)
        } else if let Some(wpath) = wide_opt {
            if let Some(opened) = open_direct_read(&wpath) {
                handles.insert(job.file_id, opened);
                Some(opened)
            } else {
                None
            }
        } else {
            None
        };

        let ok = if let Some(handle) = h {
            read_direct_chunk(
                handle,
                job.file_off,
                job.dst_addr as *mut c_void,
                job.nbytes,
                job.min_valid,
            )
        } else {
            false
        };

        if ok {
            STAT_BYTES_DISK.fetch_add(job.nbytes as u64, Ordering::Relaxed);
        }

        {
            let mut st = crate::lock(&eng.state);
            if let Some(entry) = st.entries.get_mut(&job.entry_id) {
                if !ok {
                    entry.failed = true;
                }
                if entry.pending_stripes > 0 {
                    entry.pending_stripes -= 1;
                }
                if entry.pending_stripes == 0 {
                    entry.state = if entry.failed {
                        EntryState::Failed
                    } else {
                        EntryState::Ready
                    };
                    eng.cv_done.notify_all();
                }
            }
        }
    }

    for (_, h) in handles {
        unsafe { close_handle(h) };
    }
}

/// Reserve a 4 KiB-aligned region in the cyclic pinned ring and enqueue disk read stripes.
/// Returns `Ok(entry_id)` with `refcount` incremented by `initial_ref` (1 for demand, 0 for prefetch).
fn reserve_and_schedule(
    eng: &MFlashEngine,
    api: &CudaApi,
    key: SliceKey,
    file_size: u64,
    high_priority: bool,
    initial_ref: u32,
) -> Result<(u64, bool), i32> {
    if key.size == 0 || key.offset.saturating_add(key.size) > file_size {
        return Err(ERR_BAD_ARG);
    }
    let aligned_off = key.offset & !(SECTOR - 1);
    let lead_pad = (key.offset - aligned_off) as usize;
    let raw_span = key.offset + key.size - aligned_off;
    let aligned_len = ((raw_span + SECTOR - 1) & !(SECTOR - 1)) as usize;

    let (entry_id, ring_base, ring_off, evs_to_wait, num_stripes) = {
        let mut st = crate::lock(&eng.state);
        if aligned_len > st.ring_cap {
            return Err(ERR_ALLOC);
        }

        // Deduplicate: if already present and not Failed, reuse it.
        if let Some(&existing_id) = st.key_to_id.get(&key) {
            if let Some(e) = st.entries.get_mut(&existing_id) {
                if e.state != EntryState::Failed {
                    e.refcount += initial_ref;
                    return Ok((existing_id, true));
                }
            }
        }

        // Determine start offset in cyclic ring
        let start = if st.ring_head + aligned_len <= st.ring_cap {
            st.ring_head
        } else {
            0
        };

        // Wait for any overlapping entries that are still Reserved, Reading, or being actively consumed
        loop {
            let mut blocked = false;
            for e in st.entries.values() {
                if ranges_overlap(start, aligned_len, e.ring_off, e.aligned_len) {
                    if e.state == EntryState::Reserved
                        || e.state == EntryState::Reading
                        || e.refcount > 0
                        || (!high_priority && !e.consumed)
                    {
                        blocked = true;
                        break;
                    }
                }
            }
            if !blocked {
                break;
            }
            // If a non-blocking prefetch sees active overlap, bail cleanly instead of stalling caller
            if !high_priority {
                return Err(-50);
            }
            st = match eng.cv_done.wait(st) {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            // Re-check deduplication after waking
            if let Some(&existing_id) = st.key_to_id.get(&key) {
                if let Some(e) = st.entries.get_mut(&existing_id) {
                    if e.state != EntryState::Failed {
                        e.refcount += initial_ref;
                        return Ok((existing_id, true));
                    }
                }
            }
        }

        // Evict all overlapping entries and gather their H2D completion events
        let victims: Vec<u64> = st
            .entries
            .values()
            .filter(|e| ranges_overlap(start, aligned_len, e.ring_off, e.aligned_len))
            .map(|e| e.id)
            .collect();
        let mut evs = Vec::new();
        for vid in victims {
            if let Some(v) = st.entries.remove(&vid) {
                if st.key_to_id.get(&v.key) == Some(&vid) {
                    st.key_to_id.remove(&v.key);
                }
                evs.extend(v.h2d_events);
            }
        }

        let num_stripes = ((aligned_len as u64 + STRIPE_BYTES - 1) / STRIPE_BYTES) as u32;
        let eid = st.next_entry_id;
        st.next_entry_id += 1;
        st.ring_head = start + aligned_len;

        st.entries.insert(
            eid,
            RingEntry {
                id: eid,
                key,
                ring_off: start,
                lead_pad,
                aligned_len,
                state: EntryState::Reserved,
                pending_stripes: num_stripes,
                failed: false,
                refcount: initial_ref,
                consumed: high_priority,
                h2d_events: Vec::new(),
            },
        );
        st.key_to_id.insert(key, eid);

        (eid, st.ring_base, start, evs, num_stripes)
    };

    // Synchronize any in-flight GPU H2D DMA copies from evicted slices OUTSIDE the lock
    if !evs_to_wait.is_empty() {
        for &ev in &evs_to_wait {
            unsafe { (api.event_synchronize)(ev as Event) };
        }
        let mut st = crate::lock(&eng.state);
        st.free_events.extend(evs_to_wait);
    }

    // Build and enqueue 2 MiB stripes
    let valid_end = key.offset + key.size;
    let mut jobs = Vec::with_capacity(num_stripes as usize);
    let mut cur = 0u64;
    while cur < aligned_len as u64 {
        let chunk = (aligned_len as u64 - cur).min(STRIPE_BYTES);
        let f_off = aligned_off + cur;
        let min_valid = if f_off >= valid_end {
            0
        } else {
            (valid_end - f_off).min(chunk) as u32
        };
        jobs.push(StripeJob {
            entry_id,
            file_id: key.file_id,
            file_off: f_off,
            dst_addr: ring_base + ring_off + cur as usize,
            nbytes: chunk as u32,
            min_valid,
            high_priority,
        });
        cur += chunk;
    }

    {
        let mut st = crate::lock(&eng.state);
        if let Some(e) = st.entries.get_mut(&entry_id) {
            e.state = EntryState::Reading;
        }
        if high_priority {
            for j in jobs {
                st.queue_hi.push_back(j);
            }
        } else {
            for j in jobs {
                st.queue_lo.push_back(j);
            }
        }
    }
    eng.cv_work.notify_all();
    Ok((entry_id, false))
}

/// Wait for an entry (whose `refcount` was already incremented by caller) to become Ready.
/// Returns `Ok((data_ptr, size))` or `Err`. On `Err`, decrements `refcount`.
fn wait_entry_ready(eng: &MFlashEngine, entry_id: u64) -> Result<(usize, usize), i32> {
    let mut st = crate::lock(&eng.state);
    loop {
        match st.entries.get(&entry_id) {
            Some(e) => match e.state {
                EntryState::Ready => {
                    let ptr_addr = st.ring_base + e.ring_off + e.lead_pad;
                    let sz = e.key.size as usize;
                    return Ok((ptr_addr, sz));
                }
                EntryState::Failed => {
                    if let Some(em) = st.entries.get_mut(&entry_id) {
                        em.refcount = em.refcount.saturating_sub(1);
                    }
                    eng.cv_done.notify_all();
                    return Err(-51);
                }
                EntryState::Reserved | EntryState::Reading => {
                    st = match eng.cv_done.wait(st) {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                }
            },
            None => return Err(-52),
        }
    }
}

fn finish_consume(eng: &MFlashEngine, entry_id: u64, recorded_ev: Option<usize>) {
    let mut st = crate::lock(&eng.state);
    if let Some(e) = st.entries.get_mut(&entry_id) {
        if let Some(ev) = recorded_ev {
            e.h2d_events.push(ev);
        }
        e.consumed = true;
        e.refcount = e.refcount.saturating_sub(1);
    }
    eng.cv_done.notify_all();
}

// ---------------------------------------------------------------------------
// Public API (exported via lib.rs)
// ---------------------------------------------------------------------------

pub fn init(pool_mb: u32, num_workers: u32) -> i32 {
    let api = match cuda::api() {
        Some(a) => a,
        None => return ERR_NOT_INIT,
    };
    let mut guard = crate::lock(&ENGINE);
    if guard.is_some() {
        return 0;
    }

    let cap_mb = pool_mb.clamp(64, 1536) as usize;
    let cap_bytes = cap_mb * 1024 * 1024;
    let mut p: *mut c_void = ptr::null_mut();
    let rc = unsafe { (api.host_alloc)(&mut p, cap_bytes, cuda::HOST_ALLOC_DEFAULT) };
    if rc != 0 || p.is_null() {
        return if rc == 0 { ERR_ALLOC } else { cu(rc) };
    }

    let nworkers = (num_workers as usize).clamp(1, MAX_WORKERS);
    let eng = Arc::new(MFlashEngine {
        state: Mutex::new(EngineInner {
            ring_base: p as usize,
            ring_cap: cap_bytes,
            ring_head: 0,
            next_entry_id: 1,
            entries: HashMap::with_capacity(256),
            key_to_id: HashMap::with_capacity(256),
            free_events: Vec::with_capacity(64),
            files: Vec::new(),
            path_to_id: HashMap::new(),
            queue_hi: VecDeque::with_capacity(128),
            queue_lo: VecDeque::with_capacity(256),
            stop: false,
        }),
        cv_work: Condvar::new(),
        cv_done: Condvar::new(),
        workers: Mutex::new(Vec::with_capacity(nworkers)),
    });

    {
        let mut ws = crate::lock(&eng.workers);
        for _ in 0..nworkers {
            let e_clone = Arc::clone(&eng);
            ws.push(std::thread::spawn(move || worker_main(e_clone)));
        }
    }

    *guard = Some(eng);
    STAT_INIT_OK.store(true, Ordering::Release);
    0
}

pub fn register_file(path_utf8: *const u8, path_len: usize) -> i32 {
    if path_utf8.is_null() || path_len == 0 {
        return ERR_BAD_ARG;
    }
    let bytes = unsafe { core::slice::from_raw_parts(path_utf8, path_len) };
    let Ok(path_str) = core::str::from_utf8(bytes) else {
        return ERR_BAD_ARG;
    };

    let eng = {
        let g = crate::lock(&ENGINE);
        match g.as_ref() {
            Some(e) => Arc::clone(e),
            None => return ERR_NOT_INIT,
        }
    };

    {
        let st = crate::lock(&eng.state);
        if let Some(&fid) = st.path_to_id.get(path_str) {
            return fid;
        }
    }

    let wide = to_wide_nul(path_str);
    let Some(h) = open_direct_read(&wide) else {
        return -40;
    };
    let mut fsize: i64 = 0;
    let ok_sz = unsafe { get_file_size_ex(h, &mut fsize) };
    unsafe { close_handle(h) };
    if ok_sz == 0 || fsize <= 0 {
        return -41;
    }

    let mut st = crate::lock(&eng.state);
    if let Some(&fid) = st.path_to_id.get(path_str) {
        return fid;
    }
    let fid = st.files.len() as i32;
    st.files.push(FileMeta {
        path_utf8: path_str.to_string(),
        wide_path: wide,
        file_size: fsize as u64,
    });
    st.path_to_id.insert(path_str.to_string(), fid);
    fid
}

pub fn prefetch_batch(file_id: i32, offsets: *const u64, sizes: *const u64, count: u32) -> i32 {
    if offsets.is_null() || sizes.is_null() || count == 0 {
        return 0;
    }
    let api = match cuda::api() {
        Some(a) => a,
        None => return ERR_NOT_INIT,
    };
    let eng = {
        let g = crate::lock(&ENGINE);
        match g.as_ref() {
            Some(e) => Arc::clone(e),
            None => return ERR_NOT_INIT,
        }
    };

    let (file_size, max_batch_bytes) = {
        let st = crate::lock(&eng.state);
        match st.files.get(file_id as usize) {
            Some(f) => (f.file_size, (st.ring_cap * 3) / 4),
            None => return ERR_BAD_ARG,
        }
    };

    let off_slice = unsafe { core::slice::from_raw_parts(offsets, count as usize) };
    let sz_slice = unsafe { core::slice::from_raw_parts(sizes, count as usize) };

    let mut scheduled_bytes = 0usize;
    let mut enqueued = 0i32;
    for i in 0..count as usize {
        let sz = sz_slice[i];
        if sz == 0 || (sz as usize) > max_batch_bytes {
            continue;
        }
        if scheduled_bytes + (sz as usize) > max_batch_bytes {
            break;
        }
        let key = SliceKey {
            file_id,
            offset: off_slice[i],
            size: sz,
        };
        match reserve_and_schedule(&eng, api, key, file_size, false, 0) {
            Ok((_, already_present)) => {
                if !already_present {
                    scheduled_bytes += sz as usize;
                    enqueued += 1;
                    STAT_PREFETCH_ENQUEUED.fetch_add(1, Ordering::Relaxed);
                }
            }
            Err(_) => {
                // Non-blocking prefetch stops gracefully if ring is busy with active entries
                break;
            }
        }
    }
    enqueued
}

pub fn read_to_host_and_device(
    file_id: i32,
    offset: u64,
    size: u64,
    dst_host: *mut c_void,
    dst_gpu: *mut c_void,
    stream_handle: u64,
) -> i32 {
    if size == 0 {
        return 0;
    }
    if dst_host.is_null() && dst_gpu.is_null() {
        return ERR_BAD_ARG;
    }
    let api = match cuda::api() {
        Some(a) => a,
        None => return ERR_NOT_INIT,
    };
    let eng = {
        let g = crate::lock(&ENGINE);
        match g.as_ref() {
            Some(e) => Arc::clone(e),
            None => return ERR_NOT_INIT,
        }
    };

    let file_size = {
        let st = crate::lock(&eng.state);
        match st.files.get(file_id as usize) {
            Some(f) => f.file_size,
            None => return ERR_BAD_ARG,
        }
    };

    let key = SliceKey { file_id, offset, size };
    let (entry_id, was_hit) = match reserve_and_schedule(&eng, api, key, file_size, true, 1) {
        Ok(pair) => pair,
        Err(rc) => return rc,
    };

    if was_hit {
        STAT_HITS.fetch_add(1, Ordering::Relaxed);
    } else {
        STAT_MISSES.fetch_add(1, Ordering::Relaxed);
    }

    let (src_addr, nbytes) = match wait_entry_ready(&eng, entry_id) {
        Ok(pair) => pair,
        Err(rc) => return rc,
    };

    if !dst_host.is_null() {
        unsafe {
            ptr::copy_nonoverlapping(src_addr as *const u8, dst_host as *mut u8, nbytes);
        }
    }

    let mut recorded_ev: Option<usize> = None;
    let mut err_rc = 0i32;

    if !dst_gpu.is_null() {
        let s = stream(stream_handle);
        let rc = unsafe {
            (api.memcpy_async)(dst_gpu, src_addr as *const c_void, nbytes, cuda::MEMCPY_H2D, s)
        };
        if rc != 0 {
            err_rc = cu(rc);
        } else {
            STAT_BYTES_H2D.fetch_add(nbytes as u64, Ordering::Relaxed);
            let ev_res = {
                let mut st = crate::lock(&eng.state);
                alloc_or_pop_event(&mut st, api)
            };
            match ev_res {
                Ok(ev) => {
                    let rc_ev = unsafe { (api.event_record)(ev as Event, s) };
                    if rc_ev == 0 {
                        recorded_ev = Some(ev);
                    } else {
                        unsafe { (api.stream_synchronize)(s) };
                        let mut st = crate::lock(&eng.state);
                        st.free_events.push(ev);
                    }
                }
                Err(_) => {
                    unsafe { (api.stream_synchronize)(s) };
                }
            }
        }
    }

    finish_consume(&eng, entry_id, recorded_ev);
    err_rc
}

pub fn get_stats(
    hits_out: *mut u64,
    misses_out: *mut u64,
    prefetched_out: *mut u64,
    bytes_disk_out: *mut u64,
    bytes_h2d_out: *mut u64,
) -> i32 {
    unsafe {
        if !hits_out.is_null() {
            *hits_out = STAT_HITS.load(Ordering::Relaxed);
        }
        if !misses_out.is_null() {
            *misses_out = STAT_MISSES.load(Ordering::Relaxed);
        }
        if !prefetched_out.is_null() {
            *prefetched_out = STAT_PREFETCH_ENQUEUED.load(Ordering::Relaxed);
        }
        if !bytes_disk_out.is_null() {
            *bytes_disk_out = STAT_BYTES_DISK.load(Ordering::Relaxed);
        }
        if !bytes_h2d_out.is_null() {
            *bytes_h2d_out = STAT_BYTES_H2D.load(Ordering::Relaxed);
        }
    }
    0
}

pub fn reset_stats() {
    STAT_HITS.store(0, Ordering::Relaxed);
    STAT_MISSES.store(0, Ordering::Relaxed);
    STAT_PREFETCH_ENQUEUED.store(0, Ordering::Relaxed);
    STAT_BYTES_DISK.store(0, Ordering::Relaxed);
    STAT_BYTES_H2D.store(0, Ordering::Relaxed);
}

pub fn shutdown() -> i32 {
    let eng_opt = {
        let mut g = crate::lock(&ENGINE);
        g.take()
    };
    STAT_INIT_OK.store(false, Ordering::Release);
    let Some(eng) = eng_opt else {
        return 0;
    };

    {
        let mut st = crate::lock(&eng.state);
        st.stop = true;
    }
    eng.cv_work.notify_all();
    eng.cv_done.notify_all();

    let handles: Vec<JoinHandle<()>> = {
        let mut ws = crate::lock(&eng.workers);
        core::mem::take(&mut *ws)
    };
    for h in handles {
        let _ = h.join();
    }

    if let Some(api) = cuda::api() {
        let mut st = crate::lock(&eng.state);
        for (_, e) in st.entries.drain() {
            for ev in e.h2d_events {
                unsafe {
                    (api.event_synchronize)(ev as Event);
                    (api.event_destroy)(ev as Event);
                }
            }
        }
        for ev in st.free_events.drain(..) {
            unsafe { (api.event_destroy)(ev as Event) };
        }
        if st.ring_base != 0 {
            unsafe { (api.free_host)(st.ring_base as *mut c_void) };
            st.ring_base = 0;
            st.ring_cap = 0;
        }
    }
    0
}
