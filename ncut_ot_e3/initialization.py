"""Original EEE parameter validation and fixed-capacity initialization."""
import numpy as np
import torch
from .objectives import EEEHead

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
