"""Train research U-Net on reconstructed median images and synthetic defects."""
import argparse
import json
import itertools
import hashlib
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, zoom
import torch
from torch import nn
from torch.nn import functional as F

DX, DZ, W, H = .15, .25, 640, 80
THRESHOLD = .01


def load_image(a, dx):
    a = a.astype(np.float32)
    a = zoom(a, (1, dx / DX), order=1)
    return a


def inputs(a):
    valid = np.isfinite(a)
    med = np.nanmedian(np.where(valid, a, np.nan), axis=1, keepdims=True)
    med = np.where(np.isfinite(med) & (med > 0), med, 1)
    b = np.where(valid, a / med, 0).clip(0, 4)
    out = np.zeros((7, H, W), np.float32)
    out[0, :, :a.shape[1]] = b
    out[1, :, :a.shape[1]] = valid
    scale=float(np.nanmedian(a))
    scale=scale if np.isfinite(scale) and scale>.01 else 1.
    out[2,:,:a.shape[1]]=np.where(valid,a/scale,0).clip(0,4)
    out[3,:,:a.shape[1]]=np.arange(H)[:,None]*DZ/20
    for channel,mm in enumerate((1,5,15),4):
        weight=gaussian_filter(valid.astype(float),(2,mm/DX))
        bg=gaussian_filter(np.where(valid,b,0),(2,mm/DX))/np.maximum(weight,.001)
        out[channel,:,:a.shape[1]]=np.where(valid,b-bg,0)
    return out


def pad(a):
    out = np.zeros((H, W), np.float32)
    out[:, :a.shape[1]] = a
    return out


def synthetic(rng, width):
    # Deliberately variable depth gain, smooth lateral and residual texture.
    lateral = gaussian_filter(rng.normal(size=width), rng.uniform(9, 40))
    lateral /= max(lateral.std(), .01)
    texture = gaussian_filter(rng.normal(size=(H, width)), (2, 3))
    texture /= max(texture.std(), .01)
    depth = np.exp(np.linspace(0, rng.uniform(-1, 1), H))[:, None]
    image=depth * (1 + .10*lateral + .025*texture)
    # Distal anatomical shadows are not surface-originating probe defects.
    if rng.random()<.6:
        z=np.arange(H)[:,None]*DZ
        x=np.arange(width)[None,:]*DX
        image*=1-rng.uniform(.05,.5)*np.exp(-((x-rng.uniform(0,width*DX))/rng.uniform(.5,8))**2)*(z>rng.uniform(3,15))
    return image.clip(.05).astype('f')


def inject(a, rng, clean):
    z = (np.arange(H)[:, None] + .5) * DZ
    x = (np.arange(a.shape[1])[None, :] + .5) * DX
    loss = np.zeros_like(a)
    if not clean or rng.random() > .25:
        for _ in range(rng.integers(1, 4)):
            width = rng.uniform(10,25) if rng.random()<.5 else np.exp(rng.uniform(np.log(.3), np.log(25)))
            centre = rng.uniform(0, a.shape[1]*DX)
            if rng.random() < .35:
                centre = rng.choice([0, a.shape[1]*DX]) + rng.uniform(-width/3, width/3)
            distal = rng.uniform(.5, 28)
            amplitude = rng.uniform(.05, .80)
            halfwidth = width/2 * (1 + rng.uniform(-.5, .7)*z/20)
            lateral = 1/(1+np.exp(np.clip((np.abs(x-centre-rng.uniform(-.025,.025)*z)-halfwidth)/.10, -40, 40)))
            axial = 1/(1+np.exp(np.clip((z-distal)/rng.uniform(.15, .8), -40, 40)))
            loss = 1-(1-loss)*(1-amplitude*lateral*axial)
    valid = np.isfinite(a)
    y = loss >= THRESHOLD
    # Unknown real regions never become confirmed negatives.
    weight = valid & (np.ones_like(y) if clean else y)
    return inputs(a*(1-loss)), pad(y), pad(weight), pad(loss), float(clean), inputs(a)


def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),nn.Conv2d(b,b,3,padding=1),nn.ReLU())


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1, self.e2, self.e3 = block(7,16),block(16,32),block(32,64)
        self.mid = nn.Sequential(block(64,96),nn.Conv2d(96,96,3,padding=(2,8),dilation=(2,8)),nn.ReLU(),nn.Conv2d(96,96,3,padding=(2,16),dilation=(2,16)),nn.ReLU())
        self.d3,self.d2,self.d1 = block(160,64),block(96,32),block(48,16)
        self.out = nn.Conv2d(16,2,1)

    def forward(self,x):
        a=self.e1(x); b=self.e2(F.max_pool2d(a,2)); c=self.e3(F.max_pool2d(b,2))
        d=self.mid(F.max_pool2d(c,2))
        for skip,layer in ((c,self.d3),(b,self.d2),(a,self.d1)):
            d=layer(torch.cat((F.interpolate(d,size=skip.shape[-2:],mode='nearest'),skip),1))
        return self.out(d)


def trace(probability, valid, pitch_mm, params=(.5,1.,.25,1.)):
    from usqa.analysis import trace_surface_loss
    threshold,onset,gap,width=params
    minimum=max(1,int(np.ceil(width*pitch_mm/DX-1e-6)))
    region,_,_=trace_surface_loss(np.where(valid,probability,np.nan),
                                threshold_pct=threshold,onset_rows=round(onset/DZ),
                                gap_bands=round(gap/DZ),min_width=minimum)
    return region>0


def main():
    global W
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--medians',type=Path,default=Path('development/medians'))
    parser.add_argument('--steps',type=int,default=12500)
    parser.add_argument('--out',type=Path,default=Path('../unet-model'))
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--eval-cases',type=int,default=8)
    args=parser.parse_args()
    if min(args.steps,args.batch_size,args.eval_cases)<1: parser.error('Steps must be positive')
    print(f'Training on {args.device}; {args.steps*args.batch_size:,} examples',flush=True)
    torch.manual_seed(77); torch.set_num_threads(4); rng=np.random.default_rng(77)
    out=args.out; out.mkdir(parents=True,exist_ok=True)
    checkpoint=out/'checkpoint.pt'
    records=[]; provenance={}
    for p in sorted(args.medians.rglob('Median.png')):
        g=json.loads(p.with_name('Geometry.json').read_text())
        dx=g['physical_dropout_settings']['surface_column_spacing_mm']
        if not np.isclose(g['axial_spacing_mm'],DZ): raise ValueError('Unexpected axial spacing')
        if not p.with_name('Median.npz').exists(): raise ValueError('Median.npz required to preserve missing data and measured zeros')
        with np.load(p.with_name('Median.npz')) as f: image=load_image(f['image'],dx)
        if image.shape[0]!=H: raise ValueError('Unexpected analysis depth')
        group=tuple(g['group'][:2])
        provenance.setdefault(group,set()).update(g.get('studies',[]))
        records.append((group,image,g['physical_dropout_settings']['reference_element_pitch_mm']))
    if not records: parser.error('No median images found')
    W=max(8,8*int(np.ceil(max(a.shape[1] for _,a,_ in records)/8)))
    groups=sorted(set(k for k,_,_ in records))
    if len(groups)<3: parser.error('Need at least three scanner-model groups for train, validation and test')
    components=[]
    for g in groups:
        related=[c for c in components if provenance[g]&set().union(*(provenance[h] for h in c))]
        merged={g}.union(*related)
        components=[c for c in components if c not in related]+[merged]
    if len(components)<3: parser.error('Need three study-disjoint scanner-group components')
    rng.shuffle(components); n=max(1,len(components)//5)
    held=set().union(*components[:n]); test=set().union(*components[n:2*n])
    split_sets=[set(groups)-held-test,held,test]
    subjects=[set().union(*(provenance[g] for g in split)) for split in split_sets]
    if any(subjects[i]&subjects[j] for i in range(3) for j in range(i)):
        raise ValueError('Studies overlap scanner-group splits; rebuild with study-disjoint groups')
    pools={g:[a for k,a,_ in records if k==g] for g in groups if g not in held|test}
    training_groups=sorted(pools)
    validation=[(a,pitch) for g,a,pitch in records if g in held]
    testing=[(a,pitch) for g,a,pitch in records if g in test]
    model=UNet().to(args.device); opt=torch.optim.AdamW(model.parameters(),lr=.001)
    fingerprint=hashlib.sha256()
    for p in sorted(args.medians.rglob('Median.npz')):
        fingerprint.update(p.read_bytes())
        fingerprint.update(p.with_name('Geometry.json').read_bytes())
    signature=fingerprint.hexdigest()
    start=0
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location=args.device,weights_only=False)
        if saved['signature']!=signature or saved['batch_size']!=args.batch_size:
            raise ValueError('Checkpoint dataset or batch size differs')
        model.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer'])
        start=saved['step']; rng.bit_generator.state=saved['rng']
    for step in range(start,args.steps):
        examples=[]
        for i in range(args.batch_size):
            pool=pools[training_groups[rng.integers(len(training_groups))]]
            a=pool[rng.integers(len(pool))]
            clean=i%2==0
            if clean: a=synthetic(rng,a.shape[1])
            examples.append(inject(a,rng,clean))
        x,y,w,l,clean,base_x=map(lambda v:torch.tensor(np.stack(v),dtype=torch.float32,device=args.device),zip(*examples))
        pred=model(x); p=pred[:,0].sigmoid(); magnitude=pred[:,1].sigmoid()
        bce=(F.binary_cross_entropy_with_logits(pred[:,0],y,reduction='none')*w*(1+2*y)).sum()/w.sum().clamp_min(1)
        dice=1-(2*(p*y*w).sum()+1)/((p*w).sum()+(y*w).sum()+1)
        cw=w*clean[:,None,None]
        regression=((magnitude-l).abs()*cw*(1+5*y)).sum()/cw.sum().clamp_min(1)
        base_magnitude=model(base_x)[:,1].sigmoid()
        rw=w*(1-clean[:,None,None])
        regression+=(((magnitude-base_magnitude)*(1-base_magnitude).clamp_min(.1).reciprocal()-l).abs()*rw).sum()/rw.sum().clamp_min(1)
        width_error=((p*cw).sum(-1)-(y*cw).sum(-1)).abs().mean()*DX/25
        depth_error=((p*cw).sum(-2)-(y*cw).sum(-2)).abs().mean()*DZ/20
        cost=bce+dice+2*regression+width_error+.5*depth_error; opt.zero_grad(); cost.backward(); opt.step()
        if step%20==0: print(step,float(cost.detach()),flush=True)
        if (step+1)%100==0 or step+1==args.steps:
            tmp=checkpoint.with_suffix('.tmp')
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step+1,
                            rng=rng.bit_generator.state,signature=signature,batch_size=args.batch_size),tmp)
            tmp.replace(checkpoint)
    torch.save(model.state_dict(),out/'model.pt')
    model.eval()
    def maps(records,seed):
        rng=np.random.default_rng(seed)
        with torch.no_grad():
            for a,pitch in records:
                base_x=inputs(a)
                base=model(torch.tensor(base_x[None],device=args.device))[0].sigmoid().cpu().numpy()
                for _ in range(args.eval_cases):
                    x,y,w,l,_,_=inject(a,rng,False)
                    pred=model(torch.tensor(x[None],device=args.device))[0].sigmoid().cpu().numpy()
                    valid=x[1].astype(bool)
                    target=y.astype(bool)&valid
                    if target.any():
                        yield base,pred,valid,target,l,pitch
    def metrics(case,params):
        base,pred,valid,target,l,pitch
        before=trace(base[0],valid,pitch,params)
        detected=trace(pred[0],valid,pitch,params)
        depths=lambda m: np.max(np.where(m,(np.arange(H)[:,None]+1)*DZ,0),axis=0)
        cols=target.any(axis=0)
        added=detected & ~before
        # Paired response diagnostic, not specificity on unlabelled tissue.
        outside=(added & ~target & valid).sum()/max((~target & valid).sum(),1)
        delta=np.maximum(0,pred[1]-base[1])/np.maximum(1-base[1],.1)
        return dict(recall=float(detected[target].mean()),
                    paired_recall=float(added[target].mean()),
                    depth_mae_mm=float(np.abs(depths(detected)[cols]-depths(target)[cols]).mean()),
                    width_mae_mm=float(np.abs((detected&target).sum(1)-target.sum(1)).mean()*DX),
                    paired_width_mae_mm=float(np.abs(added.sum(1)-target.sum(1)).mean()*DX),
                    intensity_mae_pp=float(100*np.abs(delta[target]-l[target]).mean()),
                    outside_added=float(outside),
                    native_area=float(before.sum()/max(valid.sum(),1)))
    candidates=list(itertools.product((.35,.5,.65),(.5,1.,1.5),(.25,.5,1.),(1.,1.5)))
    sums=np.zeros(len(candidates)); count=0
    for case in maps(validation,101):
        for i,params in enumerate(candidates):
            m=metrics(case,params)
            sums[i]+=1-m['paired_recall']+m['depth_mae_mm']/20+m['paired_width_mae_mm']/20+2*m['outside_added']+m['native_area']
        count+=1
    if not count: raise RuntimeError('No valid validation cases')
    best=candidates[int(sums.argmin())]
    (out/'trace.json').write_text(json.dumps(dict(zip(('probability','onset_mm','gap_mm','minimum_width_pitches'),best)),indent=2))
    scores=[{**metrics(case,best),
             'broad':bool(case[3].sum(1).max()*DX>=10),
             'edge':bool(case[3][:,0].any() or case[3][:,int(np.flatnonzero(case[2].any(0))[-1])].any())}
            for case in maps(testing,202)]
    negatives=[]
    rng_neg=np.random.default_rng(303)
    with torch.no_grad():
        for a,pitch in testing:
            x=inputs(synthetic(rng_neg,a.shape[1]))
            pred=model(torch.tensor(x[None],device=args.device))[0,0].sigmoid().cpu().numpy()
            mask=trace(pred,x[1].astype(bool),pitch,best)
            negatives.append(float(mask.sum()/max(x[1].sum(),1)))
    if not scores: raise RuntimeError('No valid test cases')
    with (out/'cases.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(scores[0])); writer.writeheader(); writer.writerows(scores)
    report={k:float(np.mean([m[k] for m in scores if m[k] is not None])) if any(m[k] is not None for m in scores) else None for k in scores[0]}
    report['synthetic_negative_detected_fraction']=float(np.mean(negatives))
    report['strata']={label:{'cases':len(rows),**{k:float(np.mean([m[k] for m in rows if m[k] is not None])) if any(m[k] is not None for m in rows) else None for k in scores[0] if k not in ('broad','edge')}} for label,rows in [('broad',[m for m in scores if m['broad']]),('edge',[m for m in scores if m['edge']]),('narrower',[m for m in scores if not m['broad']])]}
    report.update(test_cases=len(scores),train_groups=[list(g) for g in groups if g not in held|test],
                  validation_groups=[list(g) for g in sorted(held)],test_groups=[list(g) for g in sorted(test)],
                  canvas_width=W,validation_cases=count)
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=='__main__':
    main()
