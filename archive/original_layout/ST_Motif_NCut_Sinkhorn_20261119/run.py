"""Paired fixed-graph experiments with a single optional clustering loss."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
from scipy import sparse as sp
from threadpoolctl import threadpool_limits
import torch
import torch.nn.functional as F

from objectives import EEEHead, objective, sinkhorn, soft_ncut, target_ce, transport_cost


ROOT=Path(__file__).resolve().parent
PRIOR=ROOT.parent/'SpotGene_Motif_20261118'
sys.path.insert(0,str(PRIOR))
from experiment import CACHE, DEV, SLICES, cluster_count, load_inputs, r_command, row_normalize
from model import Autoencoder

RUNS=ROOT/'runs'
GRAPHS={'G0':'B0','G1':'B7'}
VARIANTS=('E0','E1','E2','E3')
THREADS=4


def digest(path):
    import hashlib
    value=hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda:source.read(1024*1024),b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path,object_):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(object_,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def old_fit(sid,graph,seed=0):
    stage='dlpfc12' if seed==0 else 'stability'
    return PRIOR/'runs'/'main'/stage/'default'/sid/GRAPHS[graph]/f'seed{seed}'


def as_tensor(matrix):
    matrix=matrix.tocsr().astype(np.float32)
    matrix.sort_indices()
    return torch.sparse_csr_tensor(matrix.indptr.astype(np.int64),matrix.indices.astype(np.int64),matrix.data,size=matrix.shape)


def inputs(sid,graph):
    _, x,b,coords,barcodes=load_inputs(sid,64)
    archive=old_fit(sid,graph)
    cfg=read(archive/'config.json')
    assert cfg['epochs']==200 and cfg['topk']==64 and cfg['hops']==2 and cfg['device']=='cpu' and not cfg['heterophily']
    assert cfg['budget']==3 and cfg['sigma']==1.
    path=archive/'weighted_positive.npz'
    w=sp.load_npz(path).tocsr()
    if (w-w.T).nnz or w.diagonal().any() or not np.isfinite(w.data).all() or (w.data<0).any():
        raise ValueError(f'Prior graph is not symmetric, loop-free and nonnegative: {path}')
    mass=np.asarray(w.sum(axis=1)).ravel()
    wt=as_tensor(w)
    degree=torch.sparse.mm(wt,torch.ones((len(x),1),dtype=torch.float32)).squeeze(1)
    operands=(torch.from_numpy(x),as_tensor(row_normalize(b)),as_tensor(row_normalize(b.T)),
              as_tensor(row_normalize(w)),torch.from_numpy((mass==0)[:,None]),None)
    inputs_hash={name:digest(CACHE/f'{sid}_svg2000'/name) for name in ('X.npy','B.npz','barcodes.npy','coords.npy')}
    reference=dict(graph_sha256=digest(path),graph_path=str(path),input_sha256=inputs_hash,
                   fixed_graph_edges=w.nnz//2,zero_degree=int(np.count_nonzero(mass==0)))
    return operands,wt,degree,coords,barcodes,reference


def group_fit(path,z,k,seed,parameters=False):
    candidate=path/'embedding_for_r.csv'
    np.savetxt(candidate,z,delimiter=',',fmt='%.17g')
    shutil.copyfile(ROOT/'cluster.R',path/'cluster.R')
    started=perf_counter()
    with (path/'mclust.log').open('w',encoding='utf-8') as log:
        subprocess.run([r_command(),'--vanilla','cluster.R',str(k),str(seed),'parameters' if parameters else 'labels'],
                       cwd=path,stdout=log,stderr=subprocess.STDOUT,timeout=300,check=True)
    elapsed=perf_counter()-started
    p=np.loadtxt(path/'assignments.csv',dtype=int,ndmin=1)
    assert len(p)==len(z) and p.min()>=1 and p.max()<=k
    candidate.unlink()
    return p,elapsed


def initial_state(path,z):
    matrices=[torch.from_numpy(np.loadtxt(path/f'{name}.csv',delimiter=',',ndmin=dimensions)) for name,dimensions in
              [('centers',2),('covariance',2),('proportions',1),('posterior',2)]]
    centers,covariance,proportions,post=matrices
    covariance=(covariance+covariance.T)/2
    if not torch.isfinite(post).all() or float((post.sum(1)-1).abs().max())>1e-8:
        raise ValueError('Missing or invalid EEE posterior')
    start=max(float(covariance.diag().mean())*1e-5,1e-12)
    raw_error=None
    if int(torch.linalg.cholesky_ex(covariance)[1])==0:
        with torch.no_grad():
            raw=EEEHead(centers,covariance,proportions,0.)(z.double()).exp()
        raw_error=float((raw-post).abs().max())
        if raw_error>1e-5:
            raise ValueError(f'Nonmatching exact EEE initialization: {raw_error}')
    ridge=start
    identity=torch.eye(len(covariance),dtype=covariance.dtype)
    for _ in range(8):
        if int(torch.linalg.cholesky_ex(covariance+ridge*identity)[1])==0:
            break
        ridge*=10
    else:
        raise ValueError('Cannot regularize EEE covariance to SPD')
    head=EEEHead(centers,covariance,proportions,ridge).float()
    with torch.no_grad():
        q=head(z).exp()
    assert torch.isfinite(q).all() and float((q.sum(1)-1).abs().max())<1e-5
    capacities=post.mean(0).clamp_min(1e-4)
    capacities/=capacities.sum()
    audit=dict(eee_posterior_error_exact=raw_error,regularized_posterior_error=float((q.double()-post).abs().max()),
               covariance_ridge=ridge,init_prior=proportions.tolist(),fixed_capacity=capacities.tolist())
    return head.state_dict(),capacities,audit


def evaluations(path,sid,barcodes,gmm,head=None):
    from evaluate import match_clusters, reference_truth
    truth,known=reference_truth(sid,barcodes)
    merged=pd.DataFrame(dict(barcode=barcodes,reference=np.where(known,truth,'')))
    result={}
    for key,labels in [('GMM',gmm),('Head',head)]:
        if labels is None:
            continue
        aligned,_,metrics=match_clusters(truth,labels,known)
        for metric in ('ARI','NMI','Macro_F1'):
            result[f'{metric}_{key}']=metrics[metric]
        result[f'Recall_{key}']={name:float(np.mean(aligned[known&(truth==name)]==name)) for name in np.unique(truth[known])}
        merged[f'cluster_{key}']=labels
        merged[f'mapped_{key}']=aligned
    merged.to_csv(path/'predictions.csv',index=False)
    return result


def encoder_norm(loss,model):
    parameters=(model.enc1.weight,model.enc2.weight)
    grad=torch.autograd.grad(loss,parameters,retain_graph=True)
    return float(torch.stack([g.detach().square().sum() for g in grad]).sum().sqrt())


def pretrain(sid,graph,seed,data):
    path=RUNS/'checkpoints'/sid/graph/f'seed{seed}'
    marker=path/'metrics.json'
    if marker.exists():
        return path
    path.mkdir(parents=True,exist_ok=True)
    operands,_,_,coords,barcodes,reference=data
    torch.manual_seed(seed)
    model=Autoencoder(operands[0].shape[1],heterophily=False)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-5)
    process=psutil.Process()
    peak=process.memory_info().rss
    start=perf_counter()
    loss_rows=[]
    print(f'PRE {sid} {graph} seed={seed}',flush=True)
    for epoch in range(1,201):
        if epoch==151:
            optimizer.param_groups[0]['lr']=.0003
        optimizer.zero_grad(set_to_none=True)
        _,prediction=model(*operands)
        loss=F.mse_loss(prediction,operands[0])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        optimizer.step()
        peak=max(peak,process.memory_info().rss)
        loss_rows.append(dict(epoch=epoch,Rec=float(loss.detach()),seconds=perf_counter()-start))
        if epoch in (1,50,100,150,200):
            print(f'  pre {epoch:3d}: {loss_rows[-1]["Rec"]:.6f}',flush=True)
    seconds=perf_counter()-start
    with torch.no_grad():
        z,pred=model(*operands)
        rec=float(F.mse_loss(pred,operands[0]))
    previous=old_fit(sid,graph,seed)/'embedding.npy'
    replay=None
    if previous.exists():
        replay=float(np.abs(z.numpy()-np.load(previous)).max())
        if replay>5e-6:
            raise ValueError(f'Frozen 200-epoch replay differs by {replay}: {sid} {graph} {seed}')
    np.save(path/'embedding.npy',z.numpy())
    pd.DataFrame(loss_rows).to_csv(path/'training.csv',index=False)
    clusters,gmm_time=group_fit(path,z.numpy(),cluster_count(sid),seed,parameters=True)
    head,cap,audit=initial_state(path,z)
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),head=head,cap=cap),path/'pretrain.pt')
    evaluation=evaluations(path,sid,barcodes,clusters)
    save(marker,dict(slice=sid,graph=graph,loss='Pre',seed=seed,epochs=200,final_Rec=rec,pre_replay_max_error=replay,
                     checkpoint_sha256=digest(path/'pretrain.pt'),training_seconds=seconds,mclust_seconds=gmm_time,
                     rss_peak_bytes=peak,**reference,**audit,**evaluation))
    return path


def restore_head(pre,checkpoint):
    z=torch.from_numpy(np.load(pre/'embedding.npy'))
    audit=read(pre/'metrics.json')
    centers=torch.from_numpy(np.loadtxt(pre/'centers.csv',delimiter=',',ndmin=2))
    covariance=torch.from_numpy(np.loadtxt(pre/'covariance.csv',delimiter=',',ndmin=2))
    covariance=(covariance+covariance.T)/2
    proportions=torch.from_numpy(np.loadtxt(pre/'proportions.csv',ndmin=1))
    head=EEEHead(centers,covariance,proportions,audit['covariance_ridge']).float()
    head.load_state_dict(checkpoint['head'])
    with torch.no_grad():
        assert (head(z).exp().sum(1)-1).abs().max()<1e-5
    return head


def joint(sid,graph,seed,variant,data,pre):
    out=RUNS/'fits'/sid/graph/f'seed{seed}'/variant
    marker=out/'metrics.json'
    if marker.exists():
        return
    out.mkdir(parents=True,exist_ok=True)
    operands,w,degree,coords,barcodes,reference=data
    pre_meta=read(pre/'metrics.json')
    assert pre_meta['graph_sha256']==reference['graph_sha256'] and pre_meta['input_sha256']==reference['input_sha256']
    assert pre_meta['checkpoint_sha256']==digest(pre/'pretrain.pt')
    checkpoint=torch.load(pre/'pretrain.pt',weights_only=True)
    model=Autoencoder(operands[0].shape[1],heterophily=False)
    model.load_state_dict(checkpoint['model'])
    optimizer=torch.optim.Adam(model.parameters(),lr=.0003,weight_decay=1e-5)
    optimizer.load_state_dict(checkpoint['optimizer'])
    head=None if variant=='E0' else restore_head(pre,checkpoint)
    if head is not None:
        optimizer.add_param_group(dict(params=[head.centers],lr=.0003,weight_decay=0.))
    cap=checkpoint['cap']
    active_graph=bool(degree.any())
    process=psutil.Process()
    peak=process.memory_info().rss
    start=perf_counter()
    rows=[]
    print(f'JOINT {sid} {graph}-{variant} seed={seed}',flush=True)
    for epoch in range(1,101):
        optimizer.zero_grad(set_to_none=True)
        z,prediction=model(*operands)
        rec=F.mse_loss(prediction,operands[0])
        lam=.05*min(epoch/20,1.) if head is not None else 0.
        cluster=None
        detail={}
        if head is not None:
            logq=head(z)
            q=logq.exp()
            if variant=='E1':
                if active_graph:
                    cluster=soft_ncut(q,w,degree)
                else:
                    lam=0.
            else:
                ot_start=perf_counter()
                cost,control=transport_cost(logq,w,degree,.5 if variant=='E3' else 0.)
                target,numeric=sinkhorn(cost,cap)
                detail.update(**control,**numeric,ot_seconds=perf_counter()-ot_start,
                              target_mass=json.dumps(target.mean(0).tolist()))
                cluster=target_ce(logq,target)
                if numeric['solver_failed']:
                    lam=0.
            with torch.no_grad():
                mass=q.mean(0)
                entropy=-float((q*logq).sum(1).mean())
                hard_size=torch.bincount(q.argmax(1),minlength=len(cap))
                detail.update(ncut=float(soft_ncut(q,w,degree)) if active_graph else None,
                              entropy=entropy,q_mass=json.dumps(mass.tolist()),hard_mass=json.dumps(hard_size.tolist()),
                              min_mass=float(mass.min()),hard_clusters=int(hard_size.count_nonzero()),
                              effective_clusters=float(torch.exp(-(mass*mass.clamp_min(1e-20).log()).sum())),
                              min_center_distance=float(torch.pdist(head.centers).min()))
            if cluster is not None and epoch in (1,20,50,100):
                clu_grad=encoder_norm(cluster,model)
                detail.update(rec_encoder_grad=encoder_norm(rec,model),clu_encoder_grad=clu_grad,
                              weighted_clu_encoder_grad=lam*clu_grad,
                              clu_center_grad=float(torch.autograd.grad(cluster,head.centers,retain_graph=True)[0].norm()))
        loss=objective(rec,cluster,lam)
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite objective for {sid}/{graph}/{variant} epoch {epoch}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        optimizer.step()
        peak=max(peak,process.memory_info().rss)
        rows.append(dict(epoch=epoch,Rec=float(rec.detach()),Clu=float(cluster.detach()) if cluster is not None else None,
                         loss=float(loss.detach()),lambda_effective=lam,seconds=perf_counter()-start,**detail))
        if epoch in (1,20,50,100):
            print(f'  joint {epoch:3d} rec={rows[-1]["Rec"]:.6f} cluster={rows[-1]["Clu"]}',flush=True)
    elapsed=perf_counter()-start
    with torch.no_grad():
        z,pred=model(*operands)
        rec=float(F.mse_loss(pred,operands[0]))
        logq=head(z) if head is not None else None
    np.save(out/'embedding.npy',z.numpy())
    np.save(out/'coords.npy',coords)
    table=pd.DataFrame(rows)
    table.to_csv(out/'training.csv',index=False)
    if head is not None:
        np.save(out/'final_Q.npy',logq.exp().numpy())
    p,cost=group_fit(out,z.numpy(),cluster_count(sid),seed)
    q_pred=None if head is None else logq.argmax(1).numpy()+1
    evaluations_=evaluations(out,sid,barcodes,p,q_pred)
    torch.save(dict(model=model.state_dict(),head=None if head is None else head.state_dict()),out/'final.pt')
    summary=dict(slice=sid,graph=graph,loss=variant,seed=seed,epochs=300,pretrain_sha256=pre_meta['checkpoint_sha256'],
                 optimizer_continued=True,final_Rec=rec,training_seconds=elapsed,mclust_seconds=cost,rss_peak_bytes=peak,
                 max_sinkhorn_col_error=float(table.col_residual.max()) if 'col_residual' in table else None,
                 max_sinkhorn_row_error=float(table.row_residual.max()) if 'row_residual' in table else None,
                 sinkhorn_failures=int(table.solver_failed.sum()) if 'solver_failed' in table else 0,
                 final_ncut=float(soft_ncut(logq.exp(),w,degree)) if head is not None and active_graph else None,
                 r_fit_fallback=('fallback 1' in (out/'mclust.log').read_text(encoding='utf-8')),
                 final_hard_clusters=int(logq.argmax(1).unique().numel()) if head is not None else None,
                 **reference,**evaluations_)
    save(marker,summary)
    print(f'DONE {sid} {graph}-{variant} seed={seed} ARI={summary["ARI_GMM"]:.4f} NMI={summary["NMI_GMM"]:.4f}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--slice',choices=SLICES,required=True)
    parser.add_argument('--graphs',choices=GRAPHS,nargs='+',default=list(GRAPHS))
    parser.add_argument('--variants',choices=VARIANTS,nargs='+',default=list(VARIANTS))
    parser.add_argument('--seeds',type=int,nargs='+',default=[0])
    parser.add_argument('--pre-only',action='store_true')
    args=parser.parse_args()
    for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[name]=str(THREADS)
    torch.set_num_threads(THREADS)
    with threadpool_limits(limits=THREADS):
        for graph in args.graphs:
            data=inputs(args.slice,graph)
            for seed in args.seeds:
                checkpoint=pretrain(args.slice,graph,seed,data)
                if not args.pre_only:
                    for variant in args.variants:
                        joint(args.slice,graph,seed,variant,data,checkpoint)


if __name__=='__main__':
    main()
