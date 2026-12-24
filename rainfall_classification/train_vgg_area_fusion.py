"""Train and evaluate fusion, statistics-only MLP, and vision-only VGG classifiers."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from report_paths import project_path, restore_paths, saved_arguments
from torch import nn
from torch.utils.data import DataLoader

from vgg_area_fusion import AreaDataset, AreaFusionModel, CLASSES, GRAY_THRESHOLDS

HERE = Path(__file__).resolve().parent


def atomic_save(checkpoint, path):
    """Flush a temporary checkpoint before replacing it and retain the previous last.pt as a fallback."""
    import shutil
    temp = path.with_suffix('.pt.tmp')
    with temp.open('wb') as f:
        torch.save(checkpoint, f)
        f.flush(); os.fsync(f.fileno())
    if path.name == 'last.pt' and path.exists():
        backup = path.with_name('previous.pt')
        shutil.copy2(path, backup.with_suffix('.pt.tmp'))
        with backup.with_suffix('.pt.tmp').open('r+b') as f:
            os.fsync(f.fileno())
        os.replace(backup.with_suffix('.pt.tmp'), backup)
    os.replace(temp, path)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed); np.random.seed(seed)


def metrics(matrix):
    c = np.asarray(matrix); diagonal = c.diagonal()
    recall = diagonal / np.maximum(c.sum(1), 1)
    precision = diagonal / np.maximum(c.sum(0), 1)
    f1 = 2*recall*precision / np.maximum(recall+precision, 1e-12)
    tp, fn, fp = int(c[3:,3:].sum()), int(c[3:,:3].sum()), int(c[:3,3:].sum())
    return dict(accuracy=float(diagonal.sum()/max(c.sum(),1)), macro_accuracy=float(recall.mean()),
        macro_f1=float(f1.mean()), severe_warning=dict(positive_classes=['Baoyu','Dabaoyu'],
        tp=tp, fn=fn, fp=fp, miss_rate=fn/max(tp+fn,1), far=fp/max(tp+fp,1), csi=tp/max(tp+fn+fp,1)),
        classes={name:dict(precision=float(precision[i]), recall_pod=float(recall[i]), f1=float(f1[i]), support=int(c[i].sum())) for i,name in enumerate(CLASSES)},
        confusion_matrix=c.tolist(), class_order=list(CLASSES))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); matrix=np.zeros((5,5), dtype=np.int64); rows=[]; total_loss=0.
    for image, stats, target, paths in loader:
        image, stats, target = image.to(device,non_blocking=True), stats.to(device,non_blocking=True), target.to(device,non_blocking=True)
        logits=model(image, stats); probs=logits.softmax(1)
        total_loss += nn.functional.cross_entropy(logits, target, reduction='sum').item()
        pred=probs.argmax(1)
        for y,p,prob,path in zip(target.cpu().tolist(),pred.cpu().tolist(),probs.cpu().tolist(),paths):
            matrix[y,p]+=1
            rows.append(dict(image=project_path(path), true=CLASSES[y], predicted=CLASSES[p], confidence=max(prob),
                             **{f'p_{name}':value for name,value in zip(CLASSES,prob)}))
    return metrics(matrix) | {'loss':total_loss/len(loader.dataset)}, rows


def loader(data, split, batch, workers, train=False, stats_only=False):
    return DataLoader(AreaDataset(data,split,augment=train,stats_only=stats_only), batch_size=batch, shuffle=train,
        num_workers=workers, persistent_workers=workers>0, pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker)


def write_report(model, data, split, checkpoint, batch, workers, device):
    report, rows=evaluate(model,loader(data,split,batch,workers,stats_only=model.mode=='stats'),device)
    report.update(data=project_path(data), split=split, model=project_path(checkpoint), mode=model.mode)
    output=checkpoint.parent.parent / f'metrics_{split}.json'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2),encoding='utf-8')
    with output.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('fusion','stats','vgg'), default='fusion')
    p.add_argument('--data', type=Path, default=HERE.parent/'processed_rainfall_dataset_temporal3')
    p.add_argument('--name')
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='0')
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--pretrained', choices=('imagenet','none'), default='imagenet')
    p.add_argument('--evaluate', type=Path, help='Evaluate a checkpoint from this script')
    p.add_argument('--resume', type=Path, help='Resume from last.pt or previous.pt with the original experiment settings')
    p.add_argument('--split', choices=('val','test'), default='val')
    a=p.parse_args()
    if a.resume and a.evaluate:p.error('--resume and --evaluate are mutually exclusive')
    resume = None
    if a.resume:
        resume=torch.load(a.resume,map_location='cpu',weights_only=True)
        if not all(k in resume for k in ('optimizer','scaler','arguments','best','best_epoch','rng')):
            p.error('Checkpoint does not contain the full training state required to resume')
        device_arg, workers_arg = a.device, a.workers
        for k,v in resume['arguments'].items():
            if k not in ('resume','evaluate'):setattr(a,k,v)
        a.device, a.workers = device_arg, workers_arg
        restore_paths(a, resume)
        a.data=Path(a.data)
    if min(a.epochs,a.batch,a.patience)<1 or a.workers<0 or not math.isfinite(a.lr) or a.lr<=0:
        p.error('epochs, batch, patience, and lr must be positive; workers must be non-negative')
    device=torch.device('cpu' if a.device=='cpu' else f'cuda:{a.device}')
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.hub.set_dir(str(HERE/'weights/torchhub'))
    if a.evaluate:
        ck=torch.load(a.evaluate,map_location='cpu',weights_only=True)
        if ck.get('format') != 'vgg_area_fusion_v1' or tuple(ck['thresholds']) != GRAY_THRESHOLDS:
            raise ValueError('Incompatible checkpoint')
        model=AreaFusionModel(ck['mode'],pretrained=False).to(device)
        model.load_state_dict(ck['state_dict'],strict=True)
        write_report(model,a.data,a.split,a.evaluate,a.batch,a.workers,device)
        return
    if not a.name:p.error('Training requires --name')
    output=a.resume.resolve().parent.parent if a.resume else HERE/'runs'/a.name
    if output.exists() and not resume:raise FileExistsError(output)
    if (a.data/'BUILD_INCOMPLETE').exists():raise ValueError('Dataset preprocessing is incomplete')
    model=AreaFusionModel(a.mode,pretrained=not resume and a.pretrained=='imagenet').to(device)
    train=loader(a.data,'train',a.batch,a.workers,True,stats_only=a.mode=='stats'); val=loader(a.data,'val',a.batch,a.workers,stats_only=a.mode=='stats')
    (output/'weights').mkdir(parents=True,exist_ok=bool(resume))
    manifest=saved_arguments(a)|dict(format='vgg_area_fusion_v1', thresholds=GRAY_THRESHOLDS,
        parameters=sum(x.numel() for x in model.parameters()), loss='ordinary CE',
        stats='original current-frame cumulative areas; 5 raw ratios, no labels as inputs',
        selection='validation accuracy only', optimizer='Adam', warmup_epochs=0,
        schedule='linear epoch LR from lr to lr*0.01', weight_decay=.0005,
        note='new standalone training loop; run --mode vgg as matched control; not identical to historical Ultralytics loop')
    if not resume:
        manifest['runtime_revision']='persistent_workers_atomic_full_resume_v2'
        (output/'experiment.json').write_text(json.dumps(manifest,default=str,ensure_ascii=False,indent=2),encoding='utf-8')
    optimizer=torch.optim.Adam(model.parameters(),lr=a.lr,weight_decay=.0005)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    best=-1.;best_epoch=0;start=time.monotonic();start_epoch=1
    if resume:
        model.load_state_dict(resume['state_dict']);optimizer.load_state_dict(resume['optimizer']);scaler.load_state_dict(resume['scaler'])
        best,best_epoch=resume['best'],resume['best_epoch'];start_epoch=resume['epoch']+1
        if start_epoch>a.epochs:raise ValueError('The original training budget has already been reached')
        start-=resume['elapsed']
        rng=resume['rng'];random.setstate(rng['python']);np.random.set_state((rng['numpy'][0],np.array(rng['numpy'][1],dtype=np.uint32),*rng['numpy'][2:]))
        torch.set_rng_state(rng['torch'])
        if device.type=='cuda' and rng['cuda']:torch.cuda.set_rng_state_all(rng['cuda'])
        # Restore metrics from the checkpoint and back up any existing CSV before replacing it.
        import shutil
        if (output/'results.csv').exists():shutil.copy2(output/'results.csv',output/f'results_before_resume_epoch{resume["epoch"]}.csv')
        if resume.get('best_state_dict') is not None:
            atomic_save(dict(format='vgg_area_fusion_v1',mode=a.mode,thresholds=GRAY_THRESHOLDS,
                             state_dict=resume['best_state_dict'],epoch=best_epoch),output/'weights/best.pt')
    history=resume.get('history',[]) if resume else []
    best_state=resume.get('best_state_dict') if resume else None
    with (output/'results.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['epoch','time','train_loss','val_loss','accuracy','macro_recall','macro_f1','csi','far','miss_rate','lr'])
        writer.writeheader()
        writer.writerows(history);f.flush()
        for epoch in range(start_epoch,a.epochs+1):
            lr=a.lr*(1-.99*(epoch-1)/max(a.epochs-1,1))
            for group in optimizer.param_groups:group['lr']=lr
            model.train();total=0.
            for image,stats,target,_ in train:
                image,stats,target=image.to(device,non_blocking=True),stats.to(device,non_blocking=True),target.to(device,non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                    loss=nn.functional.cross_entropy(model(image,stats),target)
                if not torch.isfinite(loss):raise RuntimeError('Encountered a non-finite loss')
                scaler.scale(loss).backward();scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(),10.)
                scaler.step(optimizer);scaler.update();total+=loss.item()*len(target)
            m,_=evaluate(model,val,device);w=m['severe_warning']
            row=dict(epoch=epoch,time=time.monotonic()-start,train_loss=total/len(train.dataset),val_loss=m['loss'],
                accuracy=m['accuracy'],macro_recall=m['macro_accuracy'],macro_f1=m['macro_f1'],csi=w['csi'],far=w['far'],miss_rate=w['miss_rate'],lr=lr)
            history.append(row)
            writer.writerow(row);f.flush();os.fsync(f.fileno());print(json.dumps(row),flush=True)
            checkpoint=dict(format='vgg_area_fusion_v1',mode=a.mode,thresholds=GRAY_THRESHOLDS,
                state_dict=model.state_dict(),epoch=epoch,validation=m)
            if m['accuracy']>best:
                best=m['accuracy'];best_epoch=epoch
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                atomic_save(checkpoint,output/'weights/best.pt')
            numpy_state=np.random.get_state()
            checkpoint.update(optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
                arguments=saved_arguments(a), path_base="project",
                best=best,best_epoch=best_epoch,elapsed=row['time'],history=history,best_state_dict=best_state,
                rng=dict(python=random.getstate(),numpy=(numpy_state[0],numpy_state[1].tolist(),*numpy_state[2:]),
                         torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if device.type=='cuda' else []))
            atomic_save(checkpoint,output/'weights/last.pt')
            if epoch-best_epoch>=a.patience:break
    ck=torch.load(output/'weights/best.pt',map_location=device,weights_only=True)
    model.load_state_dict(ck['state_dict'])
    write_report(model,a.data,'val',output/'weights/best.pt',a.batch,a.workers,device)


if __name__=='__main__':main()
