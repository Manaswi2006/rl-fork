"""Synthetic full-batch CUDA memory probe only; never used as training data."""
import torch
import torch.nn.functional as F
from .teacher import rm
def main():
    torch.cuda.reset_peak_memory_stats()
    nets=[rm.gen_image_net(300,300).cuda() for _ in range(3)]
    opt=torch.optim.Adam([p for net in nets for p in net.parameters()],lr=3e-4)
    y=torch.zeros(32,dtype=torch.long,device="cuda")
    scores=torch.full((32,20),1/20,device="cuda")
    loss=0
    for net in nets:
        a=net(torch.rand(32*20,3,300,300,device="cuda")).view(32,20)
        b=net(torch.rand(32*20,3,300,300,device="cuda")).view(32,20)
        loss=loss+F.cross_entropy(torch.stack([a.sum(1),b.sum(1)],1),y)
        loss=loss+5*(F.kl_div(F.log_softmax(a,1),scores,reduction="batchmean")+F.kl_div(F.log_softmax(b,1),scores,reduction="batchmean"))
    loss.backward()
    opt.step()
    torch.cuda.synchronize()
    print("300px full-size RRM batch GPU probe passed; peak allocated GiB:",torch.cuda.max_memory_allocated()/2**30)
if __name__=="__main__": main()
