"""GPU burn-in: grote FP16/FP32 matmuls op alle GPU's, met controle op rekenfouten. Gebruik: burn.py <seconden>"""
import sys, time, torch, threading
secs = int(sys.argv[1]); end = time.time() + secs
res = {}
def worker(i):
    d = f"cuda:{i}"; torch.manual_seed(i)
    a = torch.randn(16384, 16384, device=d, dtype=torch.float16) / 128
    b = torch.randn(16384, 16384, device=d, dtype=torch.float16) / 128
    ref = a @ b; n = err = 0
    while time.time() < end:
        for _ in range(20): c = a @ b
        n += 20
        if not torch.equal(c, ref): err += 1
        torch.cuda.synchronize(d)
    res[i] = (n, err)
ts = [threading.Thread(target=worker, args=(i,)) for i in range(torch.cuda.device_count())]
[t.start() for t in ts]; [t.join() for t in ts]
for i, (n, e) in sorted(res.items()): print(f"GPU{i}: {n} matmuls, afwijkingen: {e}")
sys.exit(0 if len(res) == torch.cuda.device_count() and not any(e for _, e in res.values()) else 1)
