import torch
import torch.distributed as dist

###################
# Distributed
###################

def dist_cat(tensor_in):
    if dist.is_available() and dist.is_initialized():
        shape = list(tensor_in.shape)
        shape[0] *= dist.get_world_size()
        tensor_out = torch.zeros(shape, dtype=tensor_in.dtype, device=tensor_in.device)
        dist.all_gather_into_tensor(tensor_out, tensor_in)
        return tensor_out
    else:
        return tensor_in

def rank_zero():
    return dist.get_rank() == 0