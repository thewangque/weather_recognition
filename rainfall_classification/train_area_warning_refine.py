"""Fine-tune AGS-VSFNet with asymmetric group supervision."""
import argparse
import csv
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from report_paths import project_path, restore_paths, saved_arguments
from torch.nn import functional as F

from train_vgg_area_fusion import atomic_save, evaluate, loader
from vgg_area_fusion import AreaFusionModel, GRAY_THRESHOLDS

HERE = Path(__file__).resolve().parent
FORMAT = 'area_warning_refine_v1'


def grouped_loss(logits, target, strength, fn_cost, fp_cost):
    z = logits.float()
    ce = F.cross_entropy(z, target)
    norm = torch.logsumexp(z, dim=1)
    severe = target >= 3
    group = torch.where(severe,
        fn_cost*(norm-torch.logsumexp(z[:,3:], dim=1)),
        fp_cost*(norm-torch.logsumexp(z[:,:3], dim=1))).mean()
    return ce + strength*group


def state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def export(model, data, split, checkpoint, batch, workers, device):
    m, rows = evaluate(model,loader(data,split,batch,workers),device)
    m.update(data=project_path(data),split=split,model=project_path(checkpoint),mode='fusion')
    output=checkpoint.parent.parent/f'metrics_{checkpoint.stem}_{split}.json'
    output.write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8')
    with output.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f'REPORT {output}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default=str(HERE.parent/'processed_rainfall_dataset_temporal3'))
    p.add_argument('--checkpoint',default=str(HERE/'runs/vgg16_area_fusion_seed0/weights/best.pt'))
    p.add_argument('--name')
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--device',default='0')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--group-weight',type=float,default=0.05)
    p.add_argument('--fn-cost',type=float,default=1.5)
    p.add_argument('--fp-cost',type=float,default=1.0)
    p.add_argument('--resume',type=Path)
    p.add_argument('--evaluate',type=Path)
    p.add_argument('--split',choices=('val','test'),default='val')
    a=p.parse_args()
    if a.resume and a.evaluate:p.error('--resume and --evaluate are mutually exclusive')
    resume=None
    if a.resume:
        resume=torch.load(a.resume,map_location='cpu',weights_only=True)
        if resume.get('format')!=FORMAT or 'optimizer' not in resume:p.error('Resume requires a last.pt or previous.pt checkpoint from this script')
        dev,workers=a.device,a.workers
        for k,v in resume['arguments'].items():
            if k not in ('resume','evaluate') and hasattr(a,k):setattr(a,k,v)
        restore_paths(a, resume)
        a.device,a.workers=dev,workers
    if (min(a.epochs,a.batch)<1 or a.workers<0
        or not all(math.isfinite(x) for x in (a.lr,a.group_weight,a.fn_cost,a.fp_cost))
        or min(a.lr,a.fn_cost,a.fp_cost)<=0 or a.group_weight<0):p.error('Invalid arguments')
    device=torch.device('cpu' if a.device=='cpu' else f'cuda:{a.device}')
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    source=resume or torch.load(a.evaluate or a.checkpoint,map_location='cpu',weights_only=True)
    if source.get('mode')!='fusion' or tuple(source.get('thresholds',()))!=GRAY_THRESHOLDS:
        p.error('A fusion checkpoint with matching cumulative-area encoding is required')
    model=AreaFusionModel('fusion',pretrained=False).to(device)
    model.load_state_dict(source['state_dict'],strict=True)
    if a.evaluate:
        export(model,a.data,a.split,a.evaluate,a.batch,a.workers,device);return
    if not a.name:p.error('Training requires --name')
    output=a.resume.resolve().parent.parent if resume else HERE/'runs'/a.name
    if output.exists() and not resume:raise FileExistsError(output)
    if (Path(a.data)/'BUILD_INCOMPLETE').exists():raise ValueError('Dataset preprocessing is incomplete')
    (output/'weights').mkdir(parents=True,exist_ok=bool(resume))
    train=loader(a.data,'train',a.batch,a.workers,True);val=loader(a.data,'val',a.batch,a.workers)
    optimizer=torch.optim.Adam(model.parameters(),lr=a.lr,weight_decay=.0005)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    history=[];start_epoch=1;elapsed=0.
    if resume:
        optimizer.load_state_dict(resume['optimizer']);scaler.load_state_dict(resume['scaler'])
        baseline=resume['baseline'];accuracy_state=resume['accuracy_state'];accuracy_metrics=resume['accuracy_metrics'];accuracy_epoch=resume['accuracy_epoch']
        history=resume['history'];start_epoch=resume['epoch']+1;elapsed=resume['elapsed']
        if start_epoch>a.epochs:raise ValueError('The original training budget has already been reached')
        rng=resume['rng'];random.setstate(rng['python']);np.random.set_state((rng['numpy'][0],np.array(rng['numpy'][1],dtype=np.uint32),*rng['numpy'][2:]))
        torch.set_rng_state(rng['torch'])
        if device.type=='cuda' and rng['cuda']:torch.cuda.set_rng_state_all(rng['cuda'])
        import shutil
        if (output/'results.csv').exists():shutil.copy2(output/'results.csv',output/f'results_before_resume_{resume["epoch"]}.csv')
    else:
        baseline,_=evaluate(model,val,device)
        accuracy_state=state(model);accuracy_metrics=baseline;accuracy_epoch=0
        manifest=saved_arguments(a)|dict(format=FORMAT,thresholds=GRAY_THRESHOLDS,baseline=baseline,
            initialization='fusion checkpoint; new Adam and scaler; all parameters trainable',
            loss='CE + group_weight * weighted group NLL',schedule='linear lr to lr*0.1, no warmup',
            budget='fixed epochs; no early stopping',selection='highest validation accuracy including epoch 0')
        (output/'experiment.json').write_text(json.dumps(manifest,default=str,ensure_ascii=False,indent=2),encoding='utf-8')
    def compact(weights,epoch,m):
        return dict(format=FORMAT,mode='fusion',thresholds=GRAY_THRESHOLDS,state_dict=weights,epoch=epoch,validation=m)
    atomic_save(compact(accuracy_state,accuracy_epoch,accuracy_metrics),output/'weights/best_accuracy.pt')
    start=time.monotonic()-elapsed
    fields=['epoch','time','train_loss','val_loss','accuracy','macro_recall','macro_f1','csi','far','miss_rate','lr']
    with (output/'results.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(history)
        for epoch in range(start_epoch,a.epochs+1):
            lr=a.lr*(1-.9*(epoch-1)/max(a.epochs-1,1))
            for g in optimizer.param_groups:g['lr']=lr
            model.train();total=0.
            for image,stats,target,_ in train:
                image,stats,target=image.to(device,non_blocking=True),stats.to(device,non_blocking=True),target.to(device,non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                    loss=grouped_loss(model(image,stats),target,a.group_weight,a.fn_cost,a.fp_cost)
                if not torch.isfinite(loss):raise RuntimeError('Encountered a non-finite loss')
                scaler.scale(loss).backward();scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
                scaler.step(optimizer);scaler.update();total+=loss.item()*len(target)
            m,_=evaluate(model,val,device);w=m['severe_warning']
            row=dict(epoch=epoch,time=time.monotonic()-start,train_loss=total/len(train.dataset),val_loss=m['loss'],accuracy=m['accuracy'],
                macro_recall=m['macro_accuracy'],macro_f1=m['macro_f1'],csi=w['csi'],far=w['far'],miss_rate=w['miss_rate'],lr=lr)
            history.append(row);writer.writerow(row);f.flush()
            if m['accuracy']>accuracy_metrics['accuracy']:
                accuracy_state=state(model);accuracy_metrics=m;accuracy_epoch=epoch
                atomic_save(compact(accuracy_state,epoch,m),output/'weights/best_accuracy.pt')
            npstate=np.random.get_state()
            checkpoint=compact(model.state_dict(),epoch,m)
            checkpoint.update(arguments=saved_arguments(a), path_base="project",
                baseline=baseline,accuracy_state=accuracy_state,accuracy_metrics=accuracy_metrics,accuracy_epoch=accuracy_epoch,
                optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),history=history,elapsed=row['time'],
                rng=dict(python=random.getstate(),numpy=(npstate[0],npstate[1].tolist(),*npstate[2:]),torch=torch.get_rng_state(),
                         cuda=torch.cuda.get_rng_state_all() if device.type=='cuda' else []))
            atomic_save(checkpoint,output/'weights/last.pt')
            print(json.dumps(row),flush=True)
    path=output/'weights/best_accuracy.pt'
    ck=torch.load(path,map_location='cpu',weights_only=True);model.load_state_dict(ck['state_dict'])
    export(model,a.data,'val',path,a.batch,a.workers,device)


if __name__=='__main__':main()
