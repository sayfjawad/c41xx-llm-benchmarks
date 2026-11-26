import torch,time
n=torch.cuda.device_count(); x=torch.ones(256*1024*1024//4,dtype=torch.float32,device="cuda:0")
for i in range(n):
    for j in range(n):
        if i<j:
            a=x.to(f"cuda:{i}"); b=torch.empty_like(a,device=f"cuda:{j}")
            b.copy_(a); torch.cuda.synchronize(j); t=time.time()
            for _ in range(20): b.copy_(a)
            torch.cuda.synchronize(i); torch.cuda.synchronize(j)
            print(f"GPU{i}->GPU{j}: {20*a.numel()*4/(time.time()-t)/1e9:.1f} GB/s")
