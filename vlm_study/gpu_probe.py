"""Probe the same microbatch forward/backward workload at 300px."""
import os, torch
import torch.nn.functional as F
from .teacher import rm
def main():
    if os.environ.get("RL_CUDA_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["RL_CUDA_FRACTION"]),0)
    micro=int(os.environ.get("RRM_MICROBATCH","2"))
    torch.cuda.reset_peak_memory_stats()
    nets=[rm.gen_image_net(300,300).cuda() for _ in range(3)]
    opt=torch.optim.Adam([p for net in nets for p in net.parameters()],lr=3e-4)
    opt.zero_grad()
    y=torch.zeros(micro,dtype=torch.long,device="cuda")
    scores=torch.full((micro,20),1/20,device="cuda")
    for net in nets:
        a=net(torch.rand(micro*20,3,300,300,device="cuda")).view(micro,20)
        b=net(torch.rand(micro*20,3,300,300,device="cuda")).view(micro,20)
        loss=F.cross_entropy(torch.stack([a.sum(1),b.sum(1)],1),y)
        loss=loss+5*(F.kl_div(F.log_softmax(a,1),scores,reduction="batchmean")+F.kl_div(F.log_softmax(b,1),scores,reduction="batchmean"))
        loss.backward()
        del a,b,loss
    opt.step()
    with torch.no_grad():
        for net in nets: net(torch.rand(32,3,300,300,device="cuda"))
    torch.cuda.synchronize()
    print("300px microbatch GPU probe passed; peak allocated GiB:",torch.cuda.max_memory_allocated()/2**30,flush=True)
if __name__=="__main__": main()
