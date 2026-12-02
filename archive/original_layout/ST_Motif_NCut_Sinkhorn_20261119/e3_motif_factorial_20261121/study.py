
"""E3 motif factorial ablation, fixed seed and identical training protocol."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
OUT=ROOT/'runs'
sys.path.insert(0,str(PROJECT))
import run as e3
from experiment import Parameters,prepare,make_positive
from motif import adjacency,distance_kernel
from evaluate import reference_truth
from objectives import objective,transport_cost,sinkhorn,target_ce,soft_ncut

ARMS=('spatial_distance','motif_topology','motif_weights','full_motif')
PILOT=('151507','151670','151673')
SLICES=tuple(e3.SLICES)
ARCHIVE=PROJECT/'e3_feedback_graph_20261121/runs'


def inputs(sid):
    x,b,coords,ids,spatial,scores,_,_,_=prepare(sid,Parameters(64,3,2,1.))
    full=sparse.load_npz(e3.old_fit(sid,'G1')/'weighted_positive.npz').tocsr()
    _,reconstructed,_,swaps=make_positive(spatial,scores,Parameters(64,3,2,1.),'B7')
    delta=(reconstructed-full).tocsr()
    assert not delta.nnz or abs(delta.data).max()<1e-12
    kernel=distance_kernel(spatial,1.)
    all_distance=adjacency(len(ids),spatial.pairs,kernel)
    all_motif=adjacency(len(ids),spatial.pairs,kernel*scores['A6'])
    first=spatial.hops==1
    original=adjacency(len(ids),spatial.pairs[first])
    support=full.astype(bool)
    graphs=dict(spatial_distance=all_distance.multiply(original).tocsr(),
                motif_topology=all_distance.multiply(support).tocsr(),
                motif_weights=all_motif.multiply(original).tocsr(),full_motif=full)
    for name,graph in graphs.items():
        graph.eliminate_zeros()
        graph.sort_indices()
        assert (graph!=graph.T).nnz==0 and not graph.diagonal().any()
        assert np.isfinite(graph.data).all() and (graph.data>0).all()
    return x,b,coords,ids,graphs,dict(planned_swaps=len(swaps),original_edges=original.nnz//2,
                    full_edges=full.nnz//2,zero_score_candidates=int((scores['A6']==0).sum()))


def initialize_once(directory,z,k):
    attempt=directory/'initialization_attempt.json'
    if attempt.exists():
        prior=e3.read(attempt)
        if prior['status']=='completed':
            assert prior['embedding_sha256']==e3.digest(directory/'pretrain_embedding.npy')
            return
        raise RuntimeError('The single intermediate EEE attempt has already failed or was interrupted')
    np.savetxt(directory/'embedding_for_r.csv',z,delimiter=',',fmt='%.17g')
    record=dict(seed=0,calls=1,embedding_sha256=e3.digest(directory/'pretrain_embedding.npy'))
    e3.save(attempt,dict(record,status='started'))
    try:
        with (directory/'initialization.log').open('w',encoding='utf8') as log:
            subprocess.run([e3.r_command(),'--vanilla',str(ROOT/'initialize_once.R'),str(k)],cwd=directory,
                            stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
        for name in ('centers.csv','covariance.csv','proportions.csv','posterior.csv'):
            assert (directory/name).exists()
    except Exception as error:
        e3.save(attempt,dict(record,status='failed',error=str(error)))
        raise
    e3.save(attempt,dict(record,status='completed'))
    (directory/'embedding_for_r.csv').unlink()


def score(q,truth,known):
    from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
    return dict(ARI=adjusted_rand_score(truth[known],q.argmax(1)[known]),
                NMI=normalized_mutual_info_score(truth[known],q.argmax(1)[known]),
                hard_K=int(np.unique(q.argmax(1)).size))


def run_slice(sid):
    torch.set_num_threads(2)
    with threadpool_limits(2):
        x,b,coords,ids,graphs,planning=inputs(sid)
        home=OUT/sid
        home.mkdir(exist_ok=True,parents=True)
        np.save(home/'barcodes.npy',ids.astype(str))
        rows=[]
        for name,graph in graphs.items():
            directory=home/name
            directory.mkdir(exist_ok=True)
            graph_path=directory/'weighted_positive.npz'
            if graph_path.exists():
                saved=sparse.load_npz(graph_path)
                assert (saved!=graph).nnz==0
            else:
                sparse.save_npz(graph_path,graph)
            mass=np.asarray(graph.sum(1)).ravel()
            rows.append(dict(slice=sid,arm=name,edges=graph.nnz//2,zero_degree=int((mass==0).sum()),
                             mean_degree=float(np.mean(graph.getnnz(1))),components=connected_components(graph,return_labels=False),
                             **planning))
            if (directory/'metrics.json').exists():
                continue
            if name=='full_motif':
                old=ARCHIVE/sid/'seed0/A'
                meta=e3.read(old/'input_audit.json')
                assert meta['graph_sha256']==e3.digest(e3.old_fit(sid,'G1')/'weighted_positive.npz')
                np.testing.assert_array_equal(np.load(old/'barcodes.npy'),ids.astype(str))
                checkpoint=e3.RUNS/'checkpoints'/sid/'G1/seed0'
                assert meta['checkpoint_sha256']==e3.digest(checkpoint/'pretrain.pt')
                scores=dict(e3.read(old/'metrics.json'),arm=name,reused_archive=str(old),
                            primary_readout='argmax Q',pretrain_EEE_calls_new=0,final_EEE_calls_new=0)
                e3.save(directory/'metrics.json',scores)
                print(sid,name,'reused',flush=True)
                continue
            model=e3.Autoencoder(2000,heterophily=False)
            torch.manual_seed(0)
            # Recreate after setting the seed to preserve the original initializer.
            model=e3.Autoencoder(2000,heterophily=False)
            optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-5)
            operands=(torch.from_numpy(x),e3.as_tensor(e3.row_normalize(b)),e3.as_tensor(e3.row_normalize(b.T)),
                      e3.as_tensor(e3.row_normalize(graph)),torch.from_numpy((mass==0)[:,None]),None)
            w=e3.as_tensor(graph)
            degree=torch.sparse.mm(w,torch.ones(len(ids),1)).squeeze(1)
            pre=directory/'pretrain.pt'
            if not pre.exists():
                trace=[]
                for epoch in range(1,201):
                    if epoch==151:
                        optimizer.param_groups[0]['lr']=.0003
                    optimizer.zero_grad(set_to_none=True)
                    _,prediction=model(*operands)
                    loss=F.mse_loss(prediction,operands[0])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                    optimizer.step()
                    trace.append(dict(epoch=epoch,MSE=float(loss.detach())))
                with torch.no_grad():
                    z,_=model(*operands)
                torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict()),pre)
                np.save(directory/'pretrain_embedding.npy',z.numpy())
                pd.DataFrame(trace).to_csv(directory/'pretrain_trace.csv',index=False)
            else:
                state=torch.load(pre,weights_only=True)
                model.load_state_dict(state['model'])
                optimizer.load_state_dict(deepcopy(state['optimizer']))
            z0=np.load(directory/'pretrain_embedding.npy')
            try:
                initialize_once(directory,z0,e3.cluster_count(sid))
                head_state,capacity,head_audit=e3.initial_state(directory,torch.from_numpy(z0))
            except (RuntimeError,subprocess.CalledProcessError,AssertionError,ValueError) as error:
                e3.save(directory/'metrics.json',dict(slice=sid,arm=name,status='initialization_failed',error=str(error),
                           ARI=None,NMI=None,hard_K=0,pretrain_EEE_calls_new=1,final_EEE_calls_new=0))
                print(sid,name,'initialization_failed',flush=True)
                continue
            # Build the head from the initialized parameters, following original E3's precision and ridge handling.
            from objectives import EEEHead
            centers=torch.from_numpy(np.loadtxt(directory/'centers.csv',delimiter=',',ndmin=2))
            cov=torch.from_numpy(np.loadtxt(directory/'covariance.csv',delimiter=',',ndmin=2))
            cov=(cov+cov.T)/2
            prior=torch.from_numpy(np.loadtxt(directory/'proportions.csv',ndmin=1))
            head=EEEHead(centers,cov,prior,head_audit['covariance_ridge']).float()
            head.load_state_dict(head_state)
            optimizer.add_param_group(dict(params=[head.centers],lr=.0003,weight_decay=0.))
            trace=[]
            for epoch in range(1,101):
                optimizer.zero_grad(set_to_none=True)
                z,prediction=model(*operands)
                rec=F.mse_loss(prediction,operands[0])
                logq=head(z)
                costs,_=transport_cost(logq,w,degree,.5)
                target,solver=sinkhorn(costs,capacity,tau=1.)
                ce=target_ce(logq,target)
                lam=0. if solver['solver_failed'] else .005*min(epoch/20,1.)
                loss=objective(rec,ce,lam)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite joint objective')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                optimizer.step()
                trace.append(dict(epoch=epoch,MSE=float(rec.detach()),CE=float(ce.detach()),**solver))
            with torch.no_grad():
                z,prediction=model(*operands)
                logq=head(z)
                q=logq.exp().numpy()
                rec=float(F.mse_loss(prediction,operands[0]))
                cut=float(soft_ncut(logq.exp(),w,degree))
            np.save(directory/'embedding.npy',z.numpy())
            np.save(directory/'final_Q.npy',q)
            torch.save(dict(model=model.state_dict(),head=head.state_dict(),capacity=capacity),directory/'final.pt')
            pd.DataFrame(dict(barcode=ids,pred_Q=q.argmax(1)+1)).to_csv(directory/'predictions.csv',index=False)
            pd.DataFrame(trace).to_csv(directory/'training.csv',index=False)
            truth,known=reference_truth(sid,ids)
            metrics=dict(slice=sid,seed=0,arm=name,status='completed',**score(q,truth,known),
                MSE=rec,NCut=cut,solver_failures=sum(t['solver_failed'] for t in trace),graph_sha256=e3.digest(graph_path),
                pretrain_EEE_calls_new=1,final_EEE_calls_new=0,Q_mass=q.mean(0).tolist(),
                hard_counts=np.bincount(q.argmax(1),minlength=q.shape[1]).tolist(),capacity=capacity.tolist(),
                graph_used_for='all 200 pretrain and 100 joint epochs, both propagation and NCut',
                primary_readout='argmax Q',**head_audit)
            e3.save(directory/'metrics.json',metrics)
            print(sid,name,metrics['ARI'],metrics['NMI'],flush=True)
        pd.DataFrame(rows).to_csv(home/'graph_structure.csv',index=False)


def aggregate():
    rows=[]; graphs=[]
    for sid in SLICES:
        graphs.append(pd.read_csv(OUT/sid/'graph_structure.csv',dtype={'slice':str}))
        for arm in ARMS:
            value=e3.read(OUT/sid/arm/'metrics.json')
            rows.append({key:value.get(key) for key in ('slice','arm','ARI','NMI','hard_K','solver_failures',
                                                       'pretrain_EEE_calls_new','final_EEE_calls_new','status')})
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'metrics.csv',index=False)
    pd.concat(graphs).to_csv(OUT/'graph_structure.csv',index=False)
    table.groupby('arm')[['ARI','NMI']].agg(['mean','std','count']).to_csv(OUT/'means.csv')
    wide=table.pivot(index='slice',columns='arm',values=['ARI','NMI'])
    effects=[]
    comparisons=[('full_motif','spatial_distance','motif_total'),
                 ('motif_topology','spatial_distance','topology_under_distance_weights'),
                 ('motif_weights','spatial_distance','weights_on_original_topology'),
                 ('full_motif','motif_topology','weights_on_motif_topology'),
                 ('full_motif','motif_weights','topology_under_motif_weights')]
    for left,right,label in comparisons:
        for sid in SLICES:
            effects.append(dict(slice=sid,effect=label,comparison=f'{left} - {right}',
                        delta_ARI=wide.loc[sid,('ARI',left)]-wide.loc[sid,('ARI',right)],
                        delta_NMI=wide.loc[sid,('NMI',left)]-wide.loc[sid,('NMI',right)]))
    paired=pd.DataFrame(effects)
    paired.to_csv(OUT/'paired.csv',index=False)
    summary=paired.groupby('effect')[['delta_ARI','delta_NMI']].mean()
    summary['ARI_wins']=paired.groupby('effect').delta_ARI.apply(lambda x:int((x>0).sum()))
    summary['NMI_wins']=paired.groupby('effect').delta_NMI.apply(lambda x:int((x>0).sum()))
    summary.to_csv(OUT/'paired_summary.csv')
    print(table.groupby('arm')[['ARI','NMI']].mean().to_string(),flush=True)
    print(summary.to_string(),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--slice',choices=SLICES)
    parser.add_argument('--report-only',action='store_true')
    args=parser.parse_args()
    if args.slice:
        run_slice(args.slice)
        return
    if not args.report_only:
        OUT.mkdir(exist_ok=True)
        protocol=dict(slices=list(SLICES),arms=list(ARMS),seed=0,topk=64,budget=3,hops=2,sigma=1.,
              weight='A6 motif score times distance versus distance alone',topology='original first-hop versus archived G1 positive support',
              full_graph_replay=True,pretrain_epochs=200,joint_epochs=100,lambda_max=.005,eta=.5,tau=1.,
              each_graph_has_own_single_intermediate_EEE=True,final_readout='argmax Q',final_EEE_calls_new=0,
              code={str(p):e3.digest(p) for p in (Path(__file__),ROOT/'initialize_once.R',PROJECT/'objectives.py',
                                                  e3.PRIOR/'model.py',e3.PRIOR/'motif.py',e3.PRIOR/'experiment.py')})
        lock=OUT/'protocol.json'
        if lock.exists():
            assert e3.read(lock)==protocol
        else:
            e3.save(lock,protocol)
        logs=OUT/'logs'
        logs.mkdir(exist_ok=True)
        env={**os.environ,'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
        def dispatch(sid):
            with (logs/f'{sid}.log').open('a',encoding='utf8') as log:
                subprocess.run([sys.executable,'-B','-u',str(Path(__file__)),'--slice',sid],
                               cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            print('Finished',sid,flush=True)
        order=list(PILOT)+[s for s in SLICES if s not in PILOT]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(dispatch,order))
    aggregate()


if __name__=='__main__':
    main()

