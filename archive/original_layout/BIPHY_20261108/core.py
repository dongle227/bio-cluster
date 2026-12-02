"""Label-free CPU prototype. Reference labels deliberately have no reader here."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'4')
import csv, gc, hashlib, json, subprocess, tempfile, time
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
DATA=Path(os.environ.get('BIPHY_DATA',str(ROOT.parent/'DLPFC'/'DLPFC')))
KEGG=Path(os.environ.get('BIPHY_KEGG',str(ROOT.parent/'GRAST_generalization_repair_20261028'/'pathway_align_20261102'/'HSA_KEGG_Pathway.csv')))
SLICES=['151507','151508','151509','151510','151669','151670','151671','151672','151673','151674','151675','151676']

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def write_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+f'.{os.getpid()}.{time.time_ns()}.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8'); tmp.replace(path)

def decode(a):
    return np.asarray([x.decode('utf8') if isinstance(x,bytes) else str(x) for x in a])

def read_index(group):
    return decode(group[group.attrs.get('_index','_index')][:])

def norm_rows(A):
    d=np.asarray(A.sum(1)).ravel()
    return (sp.diags(1/np.maximum(d,1e-12))@A).tocsr()

def centered_rms(z):
    z=np.asarray(z,dtype=np.float32); z=z-z.mean(0,keepdims=True)
    return z/max(float(np.sqrt(np.mean(np.sum(z*z,1)))),1e-8)

def hvg_seurat(logx,n_top):
    # Scanpy Seurat-style dispersion of total-normalized counts, 20 mean bins.
    x=logx.copy(); x.data=np.expm1(x.data)
    m=np.asarray(x.mean(0)).ravel(); v=np.asarray(x.power(2).mean(0)).ravel()-m*m
    v*=x.shape[0]/max(x.shape[0]-1,1)
    means=np.log1p(m); disp=np.log(np.maximum(v/np.maximum(m,1e-12),1e-12))
    bins=pd.cut(means,bins=20)
    frame=pd.DataFrame({'disp':disp,'bin':bins})
    stats=frame.groupby('bin',observed=False).disp.agg(['mean','std','count'])
    single=stats['count']==1;stats.loc[single,'std']=stats.loc[single,'mean'];stats.loc[single,'mean']=0
    avg=stats.loc[bins,'mean'].to_numpy(); sd=stats.loc[bins,'std'].to_numpy()
    score=np.nan_to_num((disp-avg)/np.maximum(sd,1e-12),nan=-np.inf)
    return np.sort(np.argsort(score,kind='stable')[-n_top:])

def pathway_matrix(genes):
    mapping={g.upper():i for i,g in enumerate(genes)}; rr=[];cc=[];ids=[]
    with KEGG.open(encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            ix=sorted({mapping[g.strip().upper()] for g in r['NodeInfo'].split(';') if g.strip().upper() in mapping})
            if not 5<=len(ix)<=400: continue
            rr.extend(ix);cc.extend([len(ids)]*len(ix));ids.append(r['PathwayID'])
    W=sp.csr_matrix((np.ones(len(rr),np.float32),(rr,cc)),shape=(len(genes),len(ids)))
    return W,ids

def prepare(sid,n_hvg=3000,feature_selection='hvg'):
    cache=ROOT/'cache'/f'{sid}_{feature_selection}{n_hvg}';cache.mkdir(parents=True,exist_ok=True)
    if (cache/'meta.json').exists():
        m=json.loads((cache/'meta.json').read_text(encoding='utf8'))
        if m['input_sha256']!=sha(DATA/f'DLPFC_{sid}.h5ad') or m['knowledge_sha256']!=sha(KEGG):
            raise RuntimeError('cached data source changed')
        return {'X':np.load(cache/'X.npy'),'B':sp.load_npz(cache/'B.npz'),'programs':np.load(cache/'programs.npy'),
                'random_programs':np.load(cache/'random_programs.npy'),'random_Q':sp.load_npz(cache/'random_Q.npz'),
                'Q':sp.load_npz(cache/'Q.npz'),'coords':np.load(cache/'coords.npy'),'barcodes':np.load(cache/'barcodes.npy'),
                'genes':np.load(cache/'genes.npy'),'meta':m}
    path=DATA/f'DLPFC_{sid}.h5ad'
    with h5py.File(path,'r') as f:
        g=f['X']; raw=sp.csr_matrix((g['data'][:].astype(np.float32),g['indices'][:],g['indptr'][:]),shape=tuple(g.attrs['shape']))
        if np.any(raw.data<0) or not np.allclose(raw.data,np.rint(raw.data)): raise ValueError('expected raw counts')
        coords=f['obsm/spatial'][:]; bar=read_index(f['obs']); genes=read_index(f['var'])
        lib=np.asarray(raw.sum(1)).ravel()
        keep=(f['obs/in_tissue'][:].astype(bool) if 'in_tissue' in f['obs'] else np.ones(len(bar),bool))&(lib>0)
    raw=raw[keep]; coords=coords[keep];bar=bar[keep];lib=lib[keep]
    logx=(sp.diags(1e4/lib)@raw).tocsr();logx.data=np.log1p(logx.data)
    if feature_selection=='hvg':ix=hvg_seurat(logx,n_hvg)
    elif feature_selection=='seurat_v3':
        # Single-batch Seurat v3 normalized clipped-count variance, following
        # the public Scanpy algorithm without importing its full runtime.
        from skmisc.loess import loess
        r64=raw.astype(np.float64);mean=np.asarray(r64.mean(0)).ravel()
        var=(np.asarray(r64.power(2).mean(0)).ravel()-mean*mean)*raw.shape[0]/(raw.shape[0]-1)
        nonconstant=var>0;model=loess(np.log10(mean[nonconstant]),np.log10(var[nonconstant]),span=.3,degree=2);model.fit()
        est=np.zeros(len(mean));est[nonconstant]=model.outputs.fitted_values;std=np.sqrt(10**est)
        clipped=r64.copy();clipped.data=np.minimum(clipped.data,(std*np.sqrt(raw.shape[0])+mean)[clipped.indices])
        sums=np.asarray(clipped.sum(0)).ravel();squares=np.asarray(clipped.power(2).sum(0)).ravel()
        normalized=(raw.shape[0]*mean**2+squares-2*sums*mean)/((raw.shape[0]-1)*std**2)
        ix=np.sort(np.argsort(-normalized)[:n_hvg]);del r64,clipped
    elif feature_selection=='svg':
        _,_,spatial=spatial_edges(coords,6);deg=np.asarray(spatial.sum(1)).ravel();total=float(deg.sum())
        moran=np.full(logx.shape[1],-np.inf);detected=np.asarray((raw>0).sum(0)).ravel()
        for start in range(0,logx.shape[1],512):
            sl=slice(start,start+512);block=logx[:,sl].toarray();block-=block.mean(0)
            den=np.sum(block*block,0)
            value=len(coords)/total*np.sum(block*(spatial@block),0)/np.maximum(den,1e-8)
            value[(detected[sl]<100)|(den<1e-6)]=-np.inf;moran[sl]=value
        ix=np.sort(np.argsort(moran,kind='stable')[-n_hvg:]);np.save(cache/'moran_all_genes.npy',moran)
    else:raise ValueError(feature_selection)
    Qfull,ids=pathway_matrix(genes)
    # Pathway scores use all genes, avoiding the low HVG-only KEGG coverage.
    sizes=np.asarray(Qfull.sum(0)).ravel()
    scores=(logx@(Qfull@sp.diags(1/np.maximum(sizes,1)))).toarray().astype(np.float32)
    scores-=scores.mean(0);scores/=np.maximum(scores.std(0),1e-4)
    permutation=np.random.default_rng(9187).permutation(len(genes))
    random_full=Qfull[permutation]
    random_scores=(logx@(random_full@sp.diags(1/np.maximum(sizes,1)))).toarray().astype(np.float32)
    random_scores-=random_scores.mean(0);random_scores/=np.maximum(random_scores.std(0),1e-4)
    random_Q=random_full[ix].tocsr()
    B=logx[:,ix].tocsr();X=B.toarray();Q=Qfull[ix].tocsr()
    m={'slice':sid,'n_spots':len(bar),'n_hvg':len(ix),'input_sha256':sha(path),'knowledge_sha256':sha(KEGG),
       'knowledge_source':'PathCLAST HSA_KEGG_Pathway.csv, gene membership (NodeInfo), not pathway interaction edges',
       'knowledge_url':'https://github.com/sslim-aidrug/PathCLAST/blob/main/data/KEGG/HSA_KEGG_Pathway.csv',
       'pathway_count':len(ids),'pathways':ids,'covered_hvg':int(np.count_nonzero(np.asarray(Q.sum(1)).ravel())),
       'preprocess':f'normalize_total=10000; log1p; feature_selection={feature_selection}; no reference labels read',
       'removed_spots':int((~keep).sum()),'label_access':False}
    for name,a in [('X',X),('programs',scores),('random_programs',random_scores),('coords',coords),('barcodes',bar),('genes',genes[ix])]: np.save(cache/f'{name}.npy',a)
    sp.save_npz(cache/'random_Q.npz',random_Q)
    sp.save_npz(cache/'B.npz',B);sp.save_npz(cache/'Q.npz',Q);write_json(cache/'meta.json',m)
    del raw,logx,Qfull;gc.collect()
    return {'X':X,'B':B,'Q':Q,'programs':scores,'random_Q':random_Q,'random_programs':random_scores,'coords':coords,'barcodes':bar,'genes':genes[ix],'meta':m}

def spatial_edges(coords,k=6):
    dist,ix=NearestNeighbors(n_neighbors=k+1).fit(coords).kneighbors(coords)
    i=np.repeat(np.arange(len(coords)),k);j=ix[:,1:].ravel()
    # Exclude unusually long edges at tissue gaps.
    keep=dist[:,1:].ravel()<=1.6*np.median(dist[:,1])
    a=sp.csr_matrix((np.ones(keep.sum(),np.float32),(i[keep],j[keep])),shape=(len(coords),len(coords)))
    a=a.maximum(a.T);a.setdiag(0);a.eliminate_zeros()
    c=sp.triu(a,k=1).tocoo();return c.row,c.col,a

def adjacency(n,i,j,w):
    return sp.csr_matrix((np.r_[w,w],(np.r_[i,j],np.r_[j,i])),shape=(n,n))

def embed(x,dim,seed,scale=0.):
    v=x.copy();v-=v.mean(0)
    if scale: v/=np.maximum(v.std(0),.1)**scale
    with threadpool_limits(limits=4):
        return PCA(n_components=dim,svd_solver='randomized',iterated_power=5,random_state=seed).fit_transform(v).astype(np.float32)

def fit(d,cfg,seed,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if cfg.get('contrastive',False):
        from contrastive import fit_contrastive
        return fit_contrastive(d,cfg,seed,out)
    if cfg.get('neural',False):
        from neural import fit_neural
        return fit_neural(d,cfg,seed,out)
    x=d['X'];n,g=x.shape;mode=cfg.get('mode','dynamic');dim=cfg.get('dim',20)
    i,j,base=spatial_edges(d['coords'],cfg.get('neighbors',6))
    scale=cfg.get('scale',0.)
    xa=x.copy();xa-=xa.mean(0)
    if scale: xa/=np.maximum(xa.std(0),.1)**scale
    with threadpool_limits(limits=4):
        projection=PCA(n_components=dim,svd_solver='randomized',iterated_power=5,random_state=seed).fit(xa)
        z0=projection.transform(xa).astype(np.float32)
    z=z0.copy();teacher=centered_rms(z);state=xa.copy()
    B0=d['B'].copy(); B=B0.copy(); Q=d['Q'].copy(); prog=d['programs'].copy()
    knowledge=cfg.get('knowledge','real')
    if knowledge=='random':
        Q=d['random_Q'].copy();prog=d['random_programs'].copy()
    pnorm=np.linalg.norm(prog,axis=1,keepdims=True);pn=prog/np.maximum(pnorm,1e-8)
    pdiff=np.mean((pn[i]-pn[j])**2,1);pdiff/=max(float(np.median(pdiff)),1e-8)
    same=np.ones(len(i),np.float32);trace=[]; br=B.tocoo();bv=B0.data.copy()
    # CSR edge order is fixed in all rounds. No synthetic zero-count edges.
    row=np.repeat(np.arange(n),np.diff(B.indptr));col=B.indices
    for t in range(cfg.get('rounds',4)):
        if mode=='expression': break
        if mode=='spatial':
            z=embed(.5*x+.5*(norm_rows(base)@x),dim,seed,cfg.get('scale',0.));break
        # Both directions of the Spot–Gene graph are active.
        bn=norm_rows(B); gn=norm_rows(B.T)
        gene=gn@teacher
        if knowledge!='none' and Q.nnz:
            gene=(1-cfg.get('gene_prior',.2))*gene+cfg.get('gene_prior',.2)*(norm_rows(Q)@(norm_rows(Q.T)@gene))
        message=centered_rms(bn@gene)
        zm=centered_rms(z0)+cfg.get('bipartite',.2)*message
        dist=np.sum((teacher[i]-teacher[j])**2,1);dist/=max(float(np.median(dist)),1e-8)
        evidence=(dist+cfg.get('knowledge_weight',.2)*pdiff)/(1+(cfg.get('knowledge_weight',.2) if knowledge!='none' else 0)) if knowledge!='none' else dist
        target=np.exp(-evidence/cfg.get('temperature',2.)).astype(np.float32)
        if cfg.get('fixed_spatial',False): target=np.ones_like(target)
        previous=same.copy();same=.5*same+.5*target
        pos=adjacency(n,i,j,same);neg=adjacency(n,i,j,1-same)
        alpha=cfg.get('smooth',.6); beta=cfg.get('hetero',.05)
        # Low-pass same-state messages and a bounded high-pass different-state
        # channel; this prototype has no learned cell-type interaction transform.
        if cfg.get('matrix_update',False):
            low=teacher@gene.T;low-=low.mean(0)
            low*=float(np.linalg.norm(xa))/max(float(np.linalg.norm(low)),1e-8)
            low=(1-cfg.get('bipartite',.1))*xa+cfg.get('bipartite',.1)*low
            state=(1-alpha)*low+alpha*(norm_rows(pos)@state)+beta*(state-norm_rows(neg)@state)
            z=projection.transform(state).astype(np.float32)
        elif cfg.get('recursive',False):
            z=(1-alpha)*zm+alpha*(norm_rows(pos)@z)+beta*(z-norm_rows(neg)@z)
        else:
            z=(1-alpha)*zm+alpha*(norm_rows(pos)@zm)+beta*(zm-norm_rows(neg)@zm)
        z=centered_rms(z)
        teacher=centered_rms(.5*teacher+.5*z)
        if not cfg.get('fixed_bipartite',False):
            gene_norm=gene/np.maximum(np.linalg.norm(gene,axis=1,keepdims=True),1e-8)
            spot_norm=teacher/np.maximum(np.linalg.norm(teacher,axis=1,keepdims=True),1e-8)
            sim=np.empty(len(row),np.float32)
            for start in range(0,len(row),32768):
                sl=slice(start,start+32768);sim[sl]=np.sum(spot_norm[row[sl]]*gene_norm[col[sl]],1)
            desired=bv*np.exp(np.clip(cfg.get('bip_update',.5)*sim,-.7,.7))
            B.data=.5*B.data+.5*desired
        trace.append({'round':t+1,'edge_change_l1_mean':float(np.mean(abs(same-previous))),
                      'same_weight_mean':float(same.mean()),'different_weight_mean':float((1-same).mean()),
                      'bipartite_relative_change':float(np.linalg.norm(B.data-B0.data)/max(np.linalg.norm(B0.data),1e-8)),
                      'z_finite':bool(np.isfinite(z).all())})
    if cfg.get('matrix_update',False):z=embed(state,dim,seed,0.)
    np.save(out/'embedding.npy',z);np.save(out/'barcodes.npy',d['barcodes']);np.save(out/'coords.npy',d['coords'])
    sp.save_npz(out/'spot_gene_final.npz',B)
    sp.save_npz(out/'same_graph.npz',adjacency(n,i,j,same));sp.save_npz(out/'different_graph.npz',adjacency(n,i,j,1-same))
    write_json(out/'graph_trace.json',trace)
    if not np.isfinite(z).all() or np.any(B.data<0): raise RuntimeError('invalid graph or embedding')
    return z

def mclust(z,K,out):
    envroot=Path(r'C:\Users\hcd\.conda\envs\graphst_repro')
    if not (envroot/'Scripts'/'Rscript.exe').exists():
        envroot=Path(r'C:\Users\hcd\Documents\Codex\2026-10-22\ban\work\stagate_r_env')
    rh=envroot/'Lib'/'R';rh=rh if rh.exists() else envroot/'lib'/'R'
    exe=envroot/'Scripts'/'Rscript.exe'
    if not exe.exists():exe=rh/'bin'/'x64'/'Rscript.exe'
    env=os.environ.copy();env['R_HOME']=str(rh)
    env['PATH']=os.pathsep.join(map(str,[envroot,envroot/'Library'/'bin',rh/'bin'/'x64']))+os.pathsep+env.get('PATH','')
    with tempfile.TemporaryDirectory(prefix='biphy_') as td:
        td=Path(td);np.savetxt(td/'x.csv',z,delimiter=',',fmt='%.9g')
        (td/'run.R').write_bytes((ROOT/'mclust.R').read_bytes())
        proc=subprocess.run([str(exe),'--vanilla',str(td/'run.R'),str(td/'x.csv'),str(td/'y.csv'),str(K)],env=env,capture_output=True,text=True,errors='replace',timeout=180,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        (Path(out)/'mclust.log').write_text(proc.stdout+'\n'+proc.stderr,encoding='utf8')
        if proc.returncode:raise RuntimeError(proc.stderr[-1800:])
        y=pd.read_csv(td/'y.csv').prediction.to_numpy()
    if len(y)!=len(z) or len(np.unique(y))!=K:raise RuntimeError('invalid mclust assignments')
    return y

def refine(y,coords,radius=50):
    # Exact GraphST semantics including NumPy argsort tie ordering; compute
    # one distance row at a time, avoiding an N x N matrix.
    result=[]
    for xy in coords:
        order=np.sqrt(np.sum((coords-xy)**2,axis=1)).argsort()[1:radius+1]
        labels=list(y[order]);result.append(max(labels,key=labels.count))
    return np.asarray(result)
