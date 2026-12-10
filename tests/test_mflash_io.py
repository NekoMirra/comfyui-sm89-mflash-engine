import os
import random
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python import rust_bridge as rb

PATH = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("MFLASH_TEST_FILE", "")
if not PATH or not os.path.isfile(PATH):
    raise SystemExit("Usage: python tests/test_mflash_io.py <path-to-large-safetensors-file>")
fsize = os.path.getsize(PATH)

rc = rb.mflash_init(pool_mb=512, num_workers=8)
assert rc == 0, f"mflash_init failed: {rc}"
fid = rb.mflash_register_file(PATH)
assert fid >= 0, f"register_file failed: {fid}"
print(f"[INIT] pool=512MB workers=8 fid={fid} fsize={fsize/1024**3:.2f}GB", flush=True)

stream = torch.cuda.Stream()
gpu_buf = torch.empty(40 << 20, dtype=torch.uint8, device="cuda:0")
cpu_buf = torch.empty(40 << 20, dtype=torch.uint8)

# 1. Bit-exact verification across unaligned offsets, sizes, and near-EOF
random.seed(123)
cases = [
    (0, 4096),
    (17, 12345),
    (4095, 18432),
    (fsize - 12345, 12345),
    (fsize - 4096, 4096),
]
for _ in range(15):
    sz = random.choice([12288, 77777, 9 << 20, (9 << 20) + 513, 36 << 20])
    off = random.randrange(0, fsize - sz - 1)
    cases.append((off, sz))

fails = 0
with open(PATH, "rb") as f:
    for off, sz in cases:
        f.seek(off)
        expect = f.read(sz)
        gpu_buf[:sz].zero_()
        cpu_buf[:sz].zero_()
        rc = rb.mflash_read_to_host_and_device(fid, off, sz, cpu_buf.data_ptr(), gpu_buf.data_ptr(), stream.cuda_stream)
        assert rc == 0, f"read failed rc={rc} off={off} sz={sz}"
        stream.synchronize()
        if cpu_buf[:sz].numpy().tobytes() != expect:
            print(f"[FAIL HOST] off={off} sz={sz}", flush=True)
            fails += 1
        if gpu_buf[:sz].cpu().numpy().tobytes() != expect:
            print(f"[FAIL GPU] off={off} sz={sz}", flush=True)
            fails += 1
assert fails == 0, f"Total mismatches: {fails}"
print(f"[PASS] All {len(cases)} unaligned/EOF host+GPU byte-exact checks passed!", flush=True)

# 2. Throughput test: demand-miss direct NVMe -> GPU (4 GB in 36 MB Linear weight chunks)
rb.mflash_reset_stats()
base = 2 << 30
chunk = 36 << 20
n_chunks = 110  # ~3.96 GB
t0 = time.perf_counter()
for i in range(n_chunks):
    off = base + i * chunk
    rc = rb.mflash_read_to_host_and_device(fid, off, chunk, 0, gpu_buf.data_ptr(), stream.cuda_stream)
    assert rc == 0
stream.synchronize()
dt = time.perf_counter() - t0
gb = (n_chunks * chunk) / 1024**3
print(f"[DEMAND NVMe->GPU] {gb:.2f} GB in {dt:.2f}s = {gb/dt:.2f} GB/s | stats={rb.mflash_get_stats()}", flush=True)

# 3. Throughput test: MFlashKV 2-Block Lookahead Prefetch overlapped with simulated GPU compute
rb.mflash_reset_stats()
base2 = 8 << 30
block_tensors = 8
block_sz = 18 << 20  # 144 MB per block
n_blocks = 24  # ~3.45 GB
# Pre-submit block 0 and 1
def submit_block(b):
    offs = [base2 + (b * block_tensors + j) * block_sz for j in range(block_tensors)]
    szs = [block_sz] * block_tensors
    rb.mflash_prefetch_batch(fid, offs, szs)

t0 = time.perf_counter()
submit_block(0)
submit_block(1)
for b in range(n_blocks):
    if b + 2 < n_blocks:
        submit_block(b + 2)
    for j in range(block_tensors):
        off = base2 + (b * block_tensors + j) * block_sz
        rc = rb.mflash_read_to_host_and_device(fid, off, block_sz, 0, gpu_buf.data_ptr(), stream.cuda_stream)
        assert rc == 0
stream.synchronize()
dt2 = time.perf_counter() - t0
gb2 = (n_blocks * block_tensors * block_sz) / 1024**3
print(f"[LOOKAHEAD NVMe->GPU] {gb2:.2f} GB in {dt2:.2f}s = {gb2/dt2:.2f} GB/s | stats={rb.mflash_get_stats()}", flush=True)
rb.release_rust_buffers()
