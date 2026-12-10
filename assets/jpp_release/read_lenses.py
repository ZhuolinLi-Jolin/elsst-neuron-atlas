"""Standalone Qwen3.5-4B R/J++ reader. Apache-2.0; see LICENSE and NOTICE.

Source layers are zero-based block outputs, transported to block31 before
final RMSNorm. Neuron mode reads isolated dense-MLP write directions; it does
not assign a context-independent causal meaning to a neuron.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import torch
from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer

def sha256(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def verify_release(folder):
    folder=Path(folder)
    for line in (folder/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split('  ',1)
        path=folder/name
        if path.resolve().is_relative_to(folder.resolve()) is False:raise ValueError('Invalid checksum path')
        if sha256(path)!=digest:raise ValueError(f'Checksum mismatch: {name}')

class WorkspaceLenses:
    def __init__(self,release,device='auto',*,verify=True,local_files_only=False):
        self.release=Path(release)
        if verify:verify_release(self.release)
        self.contract=json.loads((self.release/'release.json').read_text())
        if device=='auto':device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        self.device=torch.device(device);torch.set_num_threads(6)
        model_id=self.contract['model_id'];revision=self.contract['model_revision']
        config=AutoConfig.from_pretrained(model_id,revision=revision,local_files_only=local_files_only).get_text_config()
        self.hf=AutoModelForCausalLM.from_pretrained(model_id,revision=revision,config=config,dtype=torch.bfloat16,attn_implementation='eager',local_files_only=local_files_only).to(self.device).eval()
        self.tokenizer=AutoTokenizer.from_pretrained(model_id,revision=revision,local_files_only=local_files_only)
        if self.tokenizer.bos_token_id is not None and hasattr(self.tokenizer,'add_bos_token'):self.tokenizer.add_bos_token=True
        for p in self.hf.parameters():p.requires_grad_(False)
        assert config.hidden_size==2560 and config.num_hidden_layers==32 and config.model_type=='qwen3_5_text'
        assert type(self.hf.model.norm).__name__=='Qwen3_5RMSNorm' and self.hf.lm_head.bias is None
        # Preserve native BF16 forward weights. Qwen3.5 norm has offset1.
        self.gain32=(1+self.hf.model.norm.weight.detach().float()).to(self.device)
        self.eps=self.hf.model.norm.eps
        self.head32=self.hf.lm_head.weight.detach().float()
        self.maps={}
        for kind in ['r','jpp']:
            payload=torch.load(self.release/'lenses'/f'{kind}.pt',map_location='cpu',weights_only=True,mmap=True)
            self.maps[kind]=payload['parameters']['jacobians']
            assert sorted(self.maps[kind])==list(range(31))
            for matrix in self.maps[kind].values():assert matrix.dtype==torch.float32 and matrix.shape==(2560,2560)
        self.excluded=torch.zeros(self.head32.shape[0],dtype=torch.bool,device=self.device)
        ids=json.loads((self.release/'excluded_token_ids.json').read_text());self.excluded[torch.tensor(ids,device=self.device)]=True

    @torch.no_grad()
    def transport(self,vector,layer,kind='jpp'):
        if layer not in range(31):raise ValueError('Layer must be a zero-based block index0..30')
        if kind not in ['r','jpp','logit']:raise ValueError(kind)
        h=torch.as_tensor(vector,device=self.device,dtype=torch.float32)
        if h.shape[-1]!=2560 or not torch.isfinite(h).all() or not (h.norm(dim=-1)>0).all():raise ValueError('Expected finite nonzero raw residual vector(s), width2560')
        return h if kind=='logit' else h@self.maps[kind][layer].to(self.device).T

    @torch.no_grad()
    def logits(self,vector,layer,kind='jpp',filtered=True):
        z=self.transport(vector,layer,kind)
        z=z*torch.rsqrt(z.square().mean(-1,keepdim=True)+self.eps)
        logits=(z*self.gain32)@self.head32.T
        return logits.masked_fill(self.excluded,float('-inf')) if filtered else logits

    @torch.no_grad()
    def read(self,vector,layer,kind='jpp',top_k=10,filtered=True):
        if not 1<=top_k<=self.head32.shape[0]:raise ValueError('Invalid top_k')
        logits=self.logits(vector,layer,kind,filtered)
        if logits.ndim!=1:raise ValueError('read expects one vector; logits supports batches')
        ids=logits.topk(top_k).indices.tolist()
        return dict(lens=kind,layer=layer,policy='filtered' if filtered else 'raw',token_ids=ids,tokens=[self.tokenizer.decode([i]) for i in ids])

    @torch.no_grad()
    def capture(self,prompt,layers,position=-1,max_length=512):
        layers=list(layers)
        if not layers or any(l not in range(31) for l in layers):raise ValueError('Source layers must be0..30')
        ids=self.tokenizer(prompt,return_tensors='pt',truncation=True,max_length=max_length).input_ids.to(self.device)
        n=ids.shape[1];pos=position if position>=0 else n+position
        if not 0<=pos<n:raise ValueError(f'Position outside tokenized prompt, length{n}')
        vectors={};handles=[]
        def hook(layer):
            def capture_output(module,inputs,output):
                h=output if torch.is_tensor(output) else output[0]
                vectors[layer]=h[0,pos].detach().float().cpu()
            return capture_output
        try:
            for l in layers:handles.append(self.hf.model.layers[l].register_forward_hook(hook(l)))
            self.hf.model(input_ids=ids,use_cache=False)
        finally:
            for handle in handles:handle.remove()
        return vectors,dict(position=pos,num_tokens=n,token_id=int(ids[0,pos]),model_id=self.contract['model_id'],model_revision=self.contract['model_revision'])

    @torch.no_grad()
    def neuron_direction(self,layer,neuron):
        if layer not in range(31):raise ValueError('Source layer must be0..30')
        matrix=self.hf.model.layers[layer].mlp.down_proj.weight
        if not 0<=neuron<matrix.shape[1]:raise ValueError(f'MLP index must be0..{matrix.shape[1]-1}')
        return matrix[:,neuron].detach().float().cpu()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release',type=Path,default=Path(__file__).resolve().parent)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--prompt');source.add_argument('--vector',type=Path);source.add_argument('--neuron',type=int,help='Dense MLP channel after gating and before down_proj; prints both signs')
    p.add_argument('--layers',type=int,nargs='+',default=[8,16,24,30]);p.add_argument('--position',type=int,default=-1)
    p.add_argument('--kind',choices=['r','jpp','logit','all'],default='all');p.add_argument('--top-k',type=int,default=10)
    p.add_argument('--raw',action='store_true');p.add_argument('--device',choices=['auto','cuda','mps','cpu'],default='auto')
    p.add_argument('--save-activation',type=Path);p.add_argument('--local-files-only',action='store_true')
    args=p.parse_args()
    if (args.vector is not None or args.neuron is not None or args.save_activation is not None) and len(args.layers)!=1:p.error('Vector/neuron/save mode requires exactly one layer')
    if args.save_activation is not None and args.prompt is None:p.error('Only prompt activations can be saved as O-lens inputs')
    model=WorkspaceLenses(args.release,args.device,local_files_only=args.local_files_only)
    kinds=['logit','r','jpp'] if args.kind=='all' else [args.kind]
    metadata={}
    if args.prompt is not None:
        vectors,metadata=model.capture(args.prompt,args.layers,args.position)
        sources=[('prompt_activation',vectors)]
        if args.save_activation is not None:
            from safetensors.torch import save_file
            save_file({'activation':vectors[args.layers[0]].contiguous()},str(args.save_activation),metadata={**{k:str(v) for k,v in metadata.items()},'layer':str(args.layers[0]),'semantics':'raw_block_output'})
    elif args.vector is not None:
        from safetensors.torch import load_file
        h=load_file(str(args.vector),device='cpu')['activation']
        if h.shape!=(2560,):raise ValueError('activation must have shape[2560]')
        sources=[('supplied_vector',{args.layers[0]:h})]
    else:
        h=model.neuron_direction(args.layers[0],args.neuron)
        sources=[('positive_mlp_write_direction',{args.layers[0]:h}),('negative_mlp_write_direction',{args.layers[0]:-h})]
    for label,vectors in sources:
        for l,h in vectors.items():
            for kind in kinds:print(json.dumps(dict(source=label,context=metadata,neuron=args.neuron,**model.read(h,l,kind,args.top_k,not args.raw)),ensure_ascii=False))

if __name__=='__main__':main()
