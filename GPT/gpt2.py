from dataclasses import dataclass    #generates __init__ __repr__ for a class automatically
import os
import math
import time
import inspect
import torch
import torch.nn as nn
import torch.nn.functional as F
from evals import render_example, iterate_examples


@dataclass
class GPTconfig:  #51.5M parameters
    block_size: int = 1024     #max sequence length
    vocab_size: int = 50257
    n_layer: int = 8#12
    n_head: int = 8#12
    n_embd: int = 512#768


class CasualSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, config.n_embd * 3)    #k, q, v 
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1
        # not really a bias, a mask!
        self.register_buffer('bias', torch.tril(torch.ones(config.block_size, config.block_size)).view(1, 1, config.block_size, config.block_size))
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        inv_freq = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        freqs = torch.outer(torch.arange(config.block_size).float(), inv_freq)
        self.register_buffer('rope_cos', freqs.cos(), persistent=False)
        self.register_buffer('rope_sin', freqs.sin(), persistent=False)

    def _apply_rope(self, x, T):
        half = self.head_dim // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        cos = self.rope_cos[:T].to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
        sin = self.rope_sin[:T].to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
        return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)

    def forward(self, x):
        B, T, C = x.size()      #batch size, sequence length, embedding_dim
        qkv = self.c_attn(x)
        # calculating q, k, v for all heads in batch and move head forward!
        # hs is head_size, nh is n_head and C is nh * hs
        # in gpt-2 nh = 12, hs = 64 so nh*hs=C => 768 (n_embd)
        q, k, v = qkv.split(self.n_embd, dim=2)
        # reshape to (B, T, nh, hs) then transpose to (B, nh, T, hs)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = self._apply_rope(q, T)
        k = self._apply_rope(k, T)
        # attn = (q @ k.transpose(-2, -1)) * (1 / math.sqrt(k.size(-1)))  #root of head_size
        # attn = attn.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
        # attn = F.softmax(attn, dim=-1)
        # y = attn @ v          #(B, nh, T, T) * (B, nh, T, hs) -> (B, nh, T, hs)

        #flash attention! andrej is not sure why those 4 above line doesn't call flash attenion in torch.compile so ya for pytorch we have to do this!
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  
        y = y.transpose(1, 2).contiguous().view(B, T, C)    # reassemble all head outputs
        y = self.c_proj(y)
        return y

class TanhGELU(nn.Module):
    # but we will use torch GLU, or else with torch.compile won't be able to recognise this as gelu and this will become a bottleneck!
    def forward(self, input):
        return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        
class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        # self.c_fc = nn.Linear(config.n_embd, config.n_embd * 4)
        # self.gelu = nn.GELU(approximate='tanh')             #as used by gpt-2
        # self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        # self.c_proj.NANOGPT_SCALE_INIT = 1
        d_ff = round(config.n_embd * 8 / 3)
        self.w_gate = nn.Linear(config.n_embd, d_ff)
        self.w_up = nn.Linear(config.n_embd, d_ff)
        self.w_down = nn.Linear(d_ff, config.n_embd)
        self.w_down.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        # x = self.c_fc(x)
        # x = self.gelu(x)
        # x = self.c_proj(x)
        # return x
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)) #SwiGLU


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        # self.ln_1 = nn.LayerNorm(config.n_embd)
        self.ln_1 = nn.RMSNorm(config.n_embd, eps=1e-5)
        self.attn = CasualSelfAttention(config)      #this is where they communicate, with each other
        # self.ln_2 = nn.LayerNorm(config.n_embd)
        self.ln_2 = nn.RMSNorm(config.n_embd, eps=1e-5)      
        self.mlp = MLP(config)                         #this is where they think individully with the information they have gathered in attn

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))  #skip connection good for gradients to flow smoothly(as derivation adds a +1 so very small grads gets +1 and doesn't vanish)
        x = x + self.mlp(self.ln_2(x))
        return x


    
class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            # wpe = nn.Embedding(config.block_size, config.n_embd),       # positional encoding
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            # ln_f = nn.LayerNorm(config.n_embd)
            ln_f = nn.RMSNorm(config.n_embd, eps=1e-5)
        ))
        # separate lm_head weight adds 50304*512 = 25,755,648 params: 50,968,400 -> 76,724,048 total (~50M -> ~76M)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)  
        # weight sharing scheme: one shared "dictionary" for both reading (wte) and predicting (lm_head)—saves params and avoids training
        # two separate lookup tables from scratch. Every time the model learns what a word means on input, it gets better at
        # predicting it on output (huge for rare words). Assigned (wte = lm_head) so self.apply(_init_weights) initializes it last.
        # self.transformer.wte.weight = self.lm_head.weight
        # Recursively applies _init_weights to every layer in init
        self.apply(self._init_weights)   

    def _init_weights(self, module):                  #default initialization for gpt2!
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, 'NANOGPT_SCALE_INIT'):  
                #scaling each layer's contribution by 1 / n**0.5 keeps total variance at 1.0, preventing activation explosion
                std *= (2 * self.config.n_layer) ** -0.5         # as each layer has 2 blocks that adds to the res MLP and Attention
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        #another this is that we are initializing this weight twice which we need not to, in weight sharing scheme! but andrej didn't fix it so ya!
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.config.block_size, f'cannot forward sequence of length {T}, block size is {self.config.block_size}'
        # pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        # pos_emb = self.transformer.wpe(pos)        #(T, n_embd)
        tok_emb = self.transformer.wte(idx)        #(B, T, n_embd)
        # x = pos_emb + tok_emb        # same positional embedding appy to every single row of the batch so brodcasting!
        x = tok_emb
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)    #(B, T, vocab_size)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))  # as cross_entropy expectes 2D tensor! we need to pass (B*T, vocab_size), (B*T)
        return logits, loss


    @classmethod
    def pre_trained(self, model_type):
        """Loading Pre-Trained GPT-2 Weights"""
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        from transformers import GPT2LMHeadModel
        print('loading weights from pretrained gpt: %s' % model_type)

        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024),
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280),
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600)
        }[model_type]
        config_args['vocab_size'] = 50257
        config_args['block_size'] = 1024

        #create a from-scrach initialized miniGPT model
        config = GPTconfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')]      #ignoring the buffer masks!

        #init a hugging face model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('attn.masked_bias')]
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')]
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        assert len(sd_keys_hf) == len(sd_keys), f'mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}'

        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, lr, betas, eps, weight_decay, device_type):
        # all of the candidate parameters (that requires grad)
        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # creating optim groups (any paramters that is 2d will be weight decayed, otherwise no)
        # all weight tensors in matmuls and embeddings decays, all in biases and layernorm don't.
        # as biases only shift activations (don't cause overfitting), and decaying layernorm gamma pulls its scale away from 1.0, squashing signals
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f'num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters')
        print(f'num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters')
        # create AdamW optimizer and use fused when 'cuda' is available because Standard AdamW launches multiple separate CUDA kernels for each parameter tensor 
        # (one for each step of the math). Setting fused=True combines these operations into a single kernel launch, significantly reducing CPU-to-GPU overhead.
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and 'cuda' in device_type
        print(f'using fused AdamW: {use_fused}')
        optimizer = torch.optim.AdamW(optim_groups, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, fused=use_fused)
        return optimizer



# get batch!
import tiktoken
# with open('input.txt', 'r') as f:
#     text = f.read()

# tokens = enc.encode(text)

# B, T = 4, 32
# buf = torch.tensor(tokens[:B*T + 1])
# x = buf[:-1].view(B, T)
# y = buf[1:].view(B, T)
# x = x.to('cuda')
# y = y.to('cuda')
# now the thing with this is that its same batch and same text so the model overfites and gets to a loss of 0.00281
import numpy as np
def load_tokens(filename):
    npt = np.load(filename)
    ptt = torch.tensor(npt, dtype=torch.long)
    return ptt

# dataloader that goes around in chunks of token over the whole file and then loops back to the starting
class DataLoader:
    def __init__(self, B, T, process_rank, num_processes, split, verbose=True):
        self.B = B
        self.T = T
        self.process_rank = process_rank
        self.num_processes = num_processes
        # with open('nanoGPT/input.txt', 'r') as f:
        #     text = f.read()
        # enc = tiktoken.get_encoding('gpt2')
        # tokens = enc.encode(text)
        # self.tokens = torch.tensor(tokens)
        # print(f'loaded {len(self.tokens)} tokens')
        # print(f'1 epoch = {len(self.tokens) // (B*T)} batches')

        assert split in {'train', 'val'}
        # get the shard filenames
        data_root = os.path.join(os.path.dirname(__file__), 'edu_fineweb10B')
        shards = os.listdir(data_root)
        shards = [s for s in shards if split in s]
        shards = sorted(shards)
        shards = [os.path.join(data_root, s) for s in shards]
        self.shards = shards
        assert len(shards) > 0, f"no shard found for split {split}"
        if verbose:
            print(f"found {len(shards)} shards for split {split}")
        # state, init at shard zero
        self.current_shard = 0
        self.tokens = load_tokens(self.shards[self.current_shard])

        # look how we are not sending this to our gpu and loading it on the cpu then later we will send x,y to cuda in training
        self.current_position = self.B * self.T * self.process_rank   # for different slice of data at each rank!

    def reset(self): # usefull for resetting the data for checking our validation loss(for overfitting!)
        self.current_shard = 0
        self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_position = self.B * self.T * self.process_rank

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position: self.current_position + B*T + 1]
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)
        self.current_position += B * T * self.num_processes     # advance the position in tensor
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.shards)   # when we run out of tokens we move to next file
            self.tokens = load_tokens(self.shards[self.current_shard]) 
            self.current_position = self.B * self.T * self.process_rank
        return x, y



def main():
    """logits dtype is FP32 by default, for our training we do not need this much precision, going with lower precision will inc TFLOPS of our gpu
    TFLOP is how many Trillion floating-point calculations per second!, So, TF32 has 19 bits compared to 32 bits of FP32, it basically drops the extra bits precision.
    """
    enc = tiktoken.get_encoding('gpt2')
    torch.set_float32_matmul_precision('high')   
    # high uses TF32 when availabe for all the matmul (not in older gpus!) goes from 1000ms -> 330ms per batch, and tok/sec: 15,000 -> 50,000 throughput!
    # this will give some performance boost but we are still memory bound as the objests are tensors are still FP32 and was just TF32 for the matmul
    # So, now we will change the forward pass dtype-> with FP16 we needed to use gradient scalers to optimize and shit, so BFP16 was introduced!
    # which works simply, so we will be doing that with autocast and autocast should only wrap forward pass not the backward pass!
    # one thing to remember here is that our paramters (weights) will still be in float32 but our activations(logits) will be in bfloat32. (mixed-precision) 50k -> 55k 


    # DDP(distributed data parallel) for using multiple GPUs -> we run separate processes that holds a full copy of the model, processes different slices of data, 
    # compute gradient independently, and average those grads across all GPUs so every model stay is sync!
    # torchrun command sets the env variable RANK, LOCAL_RANK, WORLD_SIZE
    # so we use 'torchrun --standalone --nproc_per_node=8 gpt2.py' instead of 'python gpt2.py' where 8 is the no. of gpus!
    from torch.distributed import init_process_group, destroy_process_group
    ddp = int(os.environ.get('RANK', -1)) != -1  # is this a ddp run? (do we have multiple gpus to train on yes or no!)
    if ddp:
        assert torch.cuda.is_available(),  "cuda needed for DDP"
        init_process_group(backend='nccl')
        ddp_rank = int(os.environ['RANK'])              # each process will run exact same code but with differnet ddp_Rank like 0 for 1st gpu, 7 for 8th
        ddp_local_rank = int(os.environ['LOCAL_RANK'])  # rank of gpu on single node 
        ddp_world_size = int(os.environ['WORLD_SIZE'])  # no. of gpus we have or totral no. of processes running
        device = f'cuda:{ddp_local_rank}'               # like cuda: 2 for 3rd gpu!
        torch.cuda.set_device(device)
        master_process = ddp_rank == 0                  # this will do logging, checkpointing etc.
    else:  # when ddp is false or only single gpu
        ddp_rank = 0
        ddp_local_rank = 0
        ddp_world_size = 1
        master_process = True
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device_type = "cuda" if device.startswith("cuda") else "cpu"  # pytorch can be serious about it's device vs. device_type distinction


    # Another thing in gpt3 paper is that the batch size is 0.5M meaning B*T = 0.5M, so B = 488, but we can't have that big batch_size(Not that much GPU memory)
    # so we use Gradient accumation!
    total_batch_size = 524288    # 2**19, ~0.5M a good number!
    B = 4 #micro-batch size 16
    T = 1024 #sequence length
    val_B = B # same as training micro-batch (keeps the 2,621,440-token val protocol via more batches)
    VAL_TOKENS = 20 * 128 * 1024 # GPT-2 / gpt2.py val protocol (20 batches of B=128, T=1024)
    assert total_batch_size % (B * T * ddp_world_size) == 0, "make sure total batch size is divisible by B*T * ddp_world_size" #ddp_world_size is 1 for single GPU!
    grad_accum_steps = total_batch_size // (B*T * ddp_world_size)  # 128 mini-batches for me and with B=16, it will 32 grad accum
    assert VAL_TOKENS % (val_B * T * ddp_world_size) == 0, "make sure val tokens divisible by val_B*T * ddp_world_size"
    val_loss_steps = VAL_TOKENS // (val_B * T * ddp_world_size)
    # now we have to do forward and backward pass grad_accum_step times (also new batch for each step!)
    if master_process:
        print(f'total desired batch size: {total_batch_size}')
        print(f'=> calculated gradient accumulation steps: {grad_accum_steps}')
    # as we want different slice of data to go to each gpu for training we also pass process_rank and no. of processess
    data_loader = DataLoader(B=B, T=T, process_rank=ddp_rank, num_processes=ddp_world_size, split='train', verbose=master_process) # don't have the gpu to go b=32, t=1024!
    val_loader = DataLoader(B=val_B, T=T, process_rank=ddp_rank, num_processes=ddp_world_size, split='val', verbose=master_process)

    # device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # model = GPT.pre_trained('gpt2')   #pre trained model
    model = GPT(GPTconfig(vocab_size=50304)) # multiple of 64, 128 good!
    model.to(device)
    from torch.nn.parallel import DistributedDataParallel as DDP
    import torch.distributed as dist
    if ddp:
        model = DDP(model, device_ids=[ddp_local_rank])
    raw_model = model.module if ddp else model   # always contained the raw unwrapped model used in optim!
    #Optimization!
    use_compile = True # torch.compile interferes with HellaSwag eval and Generation. use raw_model for like evals and compile works
    if use_compile:
        model = torch.compile(model)   # speedup mainly comes from reducing python overhead and GPU read/writes! (kernel fusion)
    # It compiles it as a single object without python interpreter and performance: 330ms -> 129ms per batch, and tok/sec: 55,000 -> 1,26,000 throughput!
    # without compile gpu used to do operation and then save that to its HBM(VRAM) and then takes next for calculation, and this travel time becomes the bottleneck, 
    # and with compile it uses kernel fusion and does a process in gpu sram and saves to hbm when its done so instead of many trips to HBM only some trips.

    # SRAM is small (in mb's) so can't fuse everything into one giant step!compile cannot handle large tensors (like in attention layers), so techniques like 
    # FlashAttention split data into small blocks ("tiling") that fit inside SRAM, computes everything for one block at a time, and then write the result to HBM.
    # and with F.scaled_dot_product_attention(q, k, v, is_causal=True) performance: 129ms -> 96ms per batch and tok/sec: 1,26,000 to 1,70,000

    # Another thing is we don't want ugly numbers, meaning we prefer even number with like power of 2 for ez of computation! like 64, 1024, 32, 16, 8 
    # in inference and also in training! our vocab size is 50257 which is really ugly number, so we add fake tokens and make it 50,307 good number!(multiple of 64, 128)
    # increases performence: 96ms -> 93ms and tok/sec 1,70,000 -> 1,76,000 mild increase but works!
    # for 50,257 tokens the GPU has to execute separate, slower boundary-handling kernels to clean up the leftover elements that don't fit cleanly into a tile.
    # Padding the embedding and final proj layer with 47 unused "dummy" tokens aligns the memory and matrix dimensions, giving you that free ~3–4% throughput boost
    # as gpu tensor cores process matrix multiplications in fixed tile sizes (multiples of 8, 16, 64, or 128)


    # optimizer - as gpt2 hyperparams is not publically available, and gpt3 is same architecture just bigger params! 175B.
    # so gpt3 uses adam with betas=(0.9, 0.95) and eps=1e-8
    # another thing they do is cliping the gradient at a maximum norm of 1.0 used to prevent any spikes in grand magnitude due to some anomaly in data

    # A fixed lr is not used instead we use cosine decay with a lr scheduler, we start at with Linear lr warmup over some steps, then reach the max lr 
    # and then gradually go down with cosine decay till like 10% of max_lr for rest of training (linear lr warmup prevents early instability when weights are random)
    max_lr = 6e-4
    min_lr = max_lr * 0.1 #10% of max_lr

    # as we have 10B tokens in dataset and a single step goes over total_batch_size = 524288(2**19) and we want to go till (10B / 2**19) which is 19,073. A single Epoch!
    # and warmup_steps in gpt3 paper was till 375M tokens! so 375M / 2**19 = 715
    warmup_steps = 715
    max_steps = 19073 *2
    def lr_scheduler(it):
        # Linear warmup
        if it < warmup_steps:
            return max_lr * (it + 1) / warmup_steps
        # if it > steps we use the min_lr
        if it > max_steps:
            return min_lr
        # in between we use cosine lr decay
        decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
        assert 0 <= decay_ratio <= 1
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # coeff starts at 1 and goes to 0
        return min_lr + coeff * (max_lr - min_lr)

    # create the log directory we will write checkpoints to and log to
    log_dir = 'log'
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f'log.txt')
    if master_process:
        with open(log_file, 'a') as f:
            pass

    # takes tokens, mask, and logits, returns the index of the completion with the lowest loss
    def get_most_likely_row(tokens, mask, logits):
        # evaluate the autoregressive loss at all positions
        shift_logits = (logits[..., :-1, :]).contiguous()
        shift_tokens = (tokens[..., 1:]).contiguous()
        flat_shift_logits = shift_logits.view(-1, shift_logits.size(-1))
        flat_shift_tokens = shift_tokens.view(-1)
        shift_losses = F.cross_entropy(flat_shift_logits, flat_shift_tokens, reduction='none')
        shift_losses = shift_losses.view(tokens.size(0), -1)
        # now get the average loss just for the completion region (where mask == 1), in each row
        shift_mask = (mask[..., 1:]).contiguous() # we must shift mask, so we start at the last prompt token
        masked_shift_losses = shift_losses * shift_mask
        # sum and divide by the number of 1s in the mask
        sum_loss = masked_shift_losses.sum(dim=1)
        avg_loss = sum_loss / shift_mask.sum(dim=1)
        # now we have a loss for each of the 4 completions
        # the one with the lowest loss should be the most likely
        pred_norm = avg_loss.argmin().item()
        return pred_norm


    # Weight decay shrinks weights toward zero on each step,which helps with distributing weights equally and preventing individual weights 
    # from growing too large (i.e one weight holding too much value), and reduces overfitting! also applied fused AdamW!
    # optim = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), eps=1e-8)
    optim = raw_model.configure_optimizers(lr=6e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, device_type=device_type)

    def evaluate_val_loss():
        model.eval()
        val_loader.reset()
        loss_acc = 0.0
        with torch.no_grad():
            for _ in range(val_loss_steps):
                x, y = val_loader.next_batch()
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    logits, loss = raw_model(x, y)
                loss = loss / val_loss_steps
                loss_acc += loss.detach()
        if ddp:
            dist.all_reduce(loss_acc, op=dist.ReduceOp.AVG)
        return loss_acc.item()

    for step in range(max_steps):
        t0 = time.time()
        # evaluate validation loss at every 250th step and at last step!
        if step % 250 == 0 or (step == max_steps - 1):
            val_loss_value = evaluate_val_loss()
            if master_process:
                print(f'validation loss: {val_loss_value:.4f}')
                with open(log_file, 'a') as f:
                    f.write(f'{step} val {val_loss_value:.4f}\n')

        # save periodic checkpoint after eval, before the next training update, so
        # the stored val_loss matches the saved weights exactly
        if master_process and step > 0 and step % 2000 == 0:
            checkpoint_path = os.path.join(log_dir, f"model_{step:05d}.pt")
            checkpoint = {
                'model': raw_model.state_dict(),
                'optimizer': optim.state_dict(),
                'config': raw_model.config,
                'step': step,
                'val_loss': val_loss_value
            }
            torch.save(checkpoint, checkpoint_path)


        # once in a while evaluate hellaswag
        if step % 250 == 0 or (step == max_steps - 1):
            num_correct_norm = 0
            num_total = 0
            for i, example in enumerate(iterate_examples("val")):
                # only process examples where i % ddp_world_size == ddp_rank
                if i % ddp_world_size != ddp_rank:
                    continue
                # render the example into tokens and labels
                _, tokens, mask, label = render_example(example)
                tokens = tokens.to(device)
                mask = mask.to(device)
                # get the logits
                with torch.no_grad():
                    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                        logits, loss = raw_model(tokens)
                    pred_norm = get_most_likely_row(tokens, mask, logits)
                num_total += 1
                num_correct_norm += int(pred_norm == label)
            # reduce the stats across all processes
            if ddp:
                num_total = torch.tensor(num_total, dtype=torch.long, device=device)
                num_correct_norm = torch.tensor(num_correct_norm, dtype=torch.long, device=device)
                dist.all_reduce(num_total, op=dist.ReduceOp.SUM)
                dist.all_reduce(num_correct_norm, op=dist.ReduceOp.SUM)
                num_total = num_total.item()
                num_correct_norm = num_correct_norm.item()
            acc_norm = num_correct_norm / num_total
            if master_process:
                print(f"HellaSwag accuracy: {num_correct_norm}/{num_total}={acc_norm:.4f}")
                with open(log_file, "a") as f:
                    f.write(f"{step} hella {acc_norm:.4f}\n")

        # generate once at the very end (periodic sampling during training wastes compute)
        if step == max_steps - 1:
            model.eval()
            num_return_sequences = 4
            max_length = 32
            tokens = enc.encode("Hello, I'm a language model,")
            tokens = torch.tensor(tokens, dtype=torch.long)
            tokens = tokens.unsqueeze(0).repeat(num_return_sequences, 1)
            xgen = tokens.to(device)
            sample_rng = torch.Generator(device=device)
            sample_rng.manual_seed(42 + ddp_rank)
            while xgen.size(1) < max_length:
                # forward the model to get the logits
                with torch.no_grad():
                    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                        logits, loss = raw_model(xgen) # (B, T, vocab_size)
                    # take the logits at the last position
                    logits = logits[:, -1, :] # (B, vocab_size)
                    # mask padded vocab tokens so they can't be sampled (enc.decode would fail)
                    logits[:, enc.n_vocab:] = float('-inf')
                    # get the probabilities
                    probs = F.softmax(logits, dim=-1)
                    # do top-k sampling of 50 (huggingface pipeline default)
                    # topk_probs here becomes (5, 50), topk_indices is (5, 50)
                    topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)
                    # select a token from the top-k probabilities
                    # note: multinomial does not demand the input to sum to 1
                    ix = torch.multinomial(topk_probs, 1, generator=sample_rng) # (B, 1)
                    # gather the corresponding indices
                    xcol = torch.gather(topk_indices, -1, ix) # (B, 1)
                    # append to the sequence
                    xgen = torch.cat((xgen, xcol), dim=1)
            # print the generated text
            for i in range(num_return_sequences):
                tokens = xgen[i, :max_length].tolist()
                decoded = enc.decode(tokens)
                print(f"rank {ddp_rank} sample {i}: {decoded}")


        #training loop
        model.train()
        optim.zero_grad()
        loss_accum = 0.0
        # mini batches 
        for micro_step in range(grad_accum_steps): #as we are not zeroing the grad in inner-loop, grad just accumulates(adds up) and treats it like a single batch
        # but Because PyTorch's cross-entropy loss averages over tokens in a single micro-batch (reduction='mean'), summing grad across grad_accum_steps
        # makes the grad, grad_accum_step times larger than true full batch! so we just divide by grad_accum_step to get the actual loss
            x, y = data_loader.next_batch()
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):  #mixed precision with autocasting!
                logits, loss = model(x, y)
            loss = loss / grad_accum_steps
            # as we want to print the loss over the whole batch not just at the last micro step so we add it!
            loss_accum += loss.detach()
            if ddp:
                model.require_backward_grad_sync = (micro_step == grad_accum_steps - 1)  # only sync grad for last micro step!
            loss.backward()
        if ddp:
            dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG) # averages loss over all GPU's and saves to loss_accum
        # grad clipping at max of 1.0
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        # setting lr for this iter
        lr = lr_scheduler(step)
        for param_group in optim.param_groups:
            param_group['lr'] = lr
        optim.step()
        if device_type == 'cuda':
            torch.cuda.synchronize()   #makes sure t1 is calculated after gpu completes its work(as without this cpu just hands over the task to gpu and goes to t1!)
        t1 = time.time()
        dt = (t1 - t0)*1000 #time difference in ms
        # as now tokens processed per step(not micro-step) is B*T*grad_accum_steps, also in a single step we are doing it for ddp_world_size gpu's parallelly!
        tok_sec = (data_loader.B * data_loader.T * grad_accum_steps * ddp_world_size) / (t1 - t0) 
        if master_process:
            print(f'loss at {step} is {loss_accum.item()}, lr: {lr:.4e}, norm: {norm:.4f}, dt: {dt:.2f}ms, tok/sec: {tok_sec:.2f}')
            with open(log_file, 'a') as f:
                f.write(f'{step} train {loss_accum.item():.6f}\n')

    # final checkpoint after the last optimizer update, with val_loss evaluated on the final weights
    final_val_loss = evaluate_val_loss()
    if master_process:
        checkpoint_path = os.path.join(log_dir, f"model_{max_steps:05d}.pt")
        checkpoint = {
            'model': raw_model.state_dict(),
            'optimizer': optim.state_dict(),
            'config': raw_model.config,
            'step': max_steps,
            'val_loss': final_val_loss
        }
        torch.save(checkpoint, checkpoint_path)
        print(f'final validation loss: {final_val_loss:.4f}')

    if ddp:
        destroy_process_group()



# print('loaded successfully')
# model.eval()
# num_return_sequences = 5
# max_length = 30
# import tiktoken
# enc = tiktoken.get_encoding('gpt2')
# tokens = enc.encode("Hello, I'm a language model")
# tokens = torch.tensor(tokens, dtype=torch.long)
# tokens = tokens.unsqueeze(0).repeat(num_return_sequences, 1)  #(5, 8)  as the text has 8 tokens haha
# x = tokens.to('cuda')

# # generate the 9th token! x is (B, T)=(5, 8) 
# torch.manual_seed(42)
# torch.cuda.manual_seed(42)
# while x.size(1) < max_length:
#     with torch.no_grad():
#         logits = model(x) #(B, T, vocab_size)
#         logits = logits[:, -1, :]  # take the logits at the last position! 
#         probs = F.softmax(logits, dim=-1)  #get the probabilities across vocab!
#         # do top-k sampling of 50, basically only sample from top 50 prob of vocab not all, so no rare sampling!
#         # topk_probs and topk_indices here becomes (5, 50)
#         topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)
#         ix = torch.multinomial(topk_probs, 1)      #select a token from the top-k probs
#         xcol = torch.gather(topk_indices, -1, ix)  #(B, 1) gathering the corresponding indices
#         x = torch.cat((x, xcol), dim=1) #append that token to the sequence

# #print the generated text
# for i in range(num_return_sequences):
#     tokens = x[i, :max_length].tolist()
#     decoded = enc.decode(tokens)
#     print('>', decoded)

if __name__ == "__main__":
    main()
