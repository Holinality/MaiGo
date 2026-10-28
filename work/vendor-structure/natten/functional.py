"""Exact NATTEN neighborhood indexing, implemented with ordinary PyTorch."""
import torch


def _axis(length, kernel, dilation, device):
    if kernel % 2 != 1 or length < kernel * dilation:
        raise ValueError(f'invalid neighborhood length={length}, kernel={kernel}, dilation={dilation}')
    n=kernel//2; starts=[];pbs=[]
    for index in range(length):
        di=index%dilation; ip=index//dilation; lp=(length+dilation-1)//dilation
        padded=lp*dilation-length;lp-=int(di>=dilation-padded)
        start=max(ip-n,0)+int(ip+n>=lp)*(lp-ip-n-1)
        starts.append(start*dilation+di)
        if dilation<=1:pb=n+int(index<n)*(n-index)+int(index+n>=length)*(length-index-1-n)
        elif index-n*dilation<0:pb=kernel-1-index//dilation
        elif index+n*dilation>=length:pb=(length-index-1)//dilation
        else:pb=n
        pbs.append(pb)
    step=torch.arange(kernel,device=device)
    return (torch.tensor(starts,device=device)[:,None]+step[None,:]*dilation,
            torch.tensor(pbs,device=device)[:,None]+step[None,:])


def natten1dqkrpb(query,key,rpb,kernel_size,dilation):
    index,bias_index=_axis(query.shape[2],kernel_size,dilation,query.device)
    return (query[:,:,:,None,:]*key[:,:,index,:]).sum(-1)+rpb[:,bias_index].unsqueeze(0)


def natten1dav(attn,value,kernel_size,dilation):
    index,_=_axis(value.shape[2],kernel_size,dilation,value.device)
    return (attn[...,None]*value[:,:,index,:]).sum(-2)


def natten2dqkrpb(query,key,rpb,kernel_size,dilation):
    iy,by=_axis(query.shape[2],kernel_size,dilation,query.device)
    ix,bx=_axis(query.shape[3],kernel_size,dilation,query.device)
    neighbor=key[:,:,iy[:,None,:,None],ix[None,:,None,:],:]
    scores=(query[:,:,:,:,None,None,:]*neighbor).sum(-1)
    return (scores+rpb[:,by[:,None,:,None],bx[None,:,None,:]].unsqueeze(0)).flatten(-2)


def natten2dav(attn,value,kernel_size,dilation):
    iy,_=_axis(value.shape[2],kernel_size,dilation,value.device)
    ix,_=_axis(value.shape[3],kernel_size,dilation,value.device)
    neighbor=value[:,:,iy[:,None,:,None],ix[None,:,None,:],:]
    weights=attn.reshape(*attn.shape[:-1],kernel_size,kernel_size)
    return (weights[...,None]*neighbor).sum((-3,-2))

