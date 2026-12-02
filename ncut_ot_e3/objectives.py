"""Linear-volume soft NCut and detached balanced transport."""
import torch
from torch import nn


CUT_EPS=1e-10


class EEEHead(nn.Module):
    """All clusters use the same fixed full covariance and fixed prior."""

    def __init__(self, centers, covariance, prior, ridge):
        super().__init__()
        offset=centers.mean(dim=0)
        eye=torch.eye(len(covariance),dtype=covariance.dtype,device=covariance.device)
        cholesky=torch.linalg.cholesky(covariance+ridge*eye)
        whitener=torch.linalg.solve_triangular(cholesky,eye,upper=False).T
        self.centers=nn.Parameter(centers.clone())
        self.register_buffer('offset',offset)
        self.register_buffer('whitener',whitener)
        self.register_buffer('log_prior',prior.clamp_min(1e-30).log())

    def forward(self,z):
        u=(z-self.offset)@self.whitener
        c=(self.centers-self.offset)@self.whitener
        logits=-.5*(u[:,None,:]-c[None,:,:]).square().sum(dim=2)+self.log_prior
        return torch.log_softmax(logits,dim=1)


def cut_terms(q,w,degree):
    image=w@q if w.layout==torch.strided else torch.sparse.mm(w,q)
    denominator=(degree[:,None]*q).sum(0)+CUT_EPS
    affinity=(q*image).sum(0)
    value=1-(affinity/denominator).mean()
    return value,image,denominator,affinity


def soft_ncut(q,w,degree):
    return cut_terms(q,w,degree)[0]


def ncut_gradient(q,w,degree):
    _,image,volume,association=cut_terms(q,w,degree)
    return (-2*image/volume+degree[:,None]*(association/volume.square()))/q.shape[1]


@torch.no_grad()
def transport_cost(logq,w,degree,eta):
    cost=-logq.detach().to(torch.float64)
    zero=False
    rms=0.
    if eta:
        q=logq.detach().exp()
        g=ncut_gradient(q,w,degree).to(torch.float64)
        g=g-g.mean(1,keepdim=True)
        rms=float(g.square().mean().sqrt())
        zero=rms<=1e-12 or not bool(degree.any())
        if not zero:
            cost=cost+eta*torch.clamp(g/(rms+1e-12),-5,5)
    return cost,dict(structure_rms=rms,zero_structure=zero)


def target_errors(y,p):
    row=float((y.sum(1)-1).abs().mean())
    column=float((y.mean(0)-p).abs().sum())
    return row,column


def _refine_dual(kernel,p,v,tolerance,steps=30):
    """Newton refinement of the same entropic dual, with a line search."""
    v=v-v[-1]
    identity=torch.eye(len(p)-1,dtype=p.dtype,device=p.device)
    for step in range(1,steps+1):
        logits=kernel+v
        y=torch.softmax(logits,dim=1)
        row,column=target_errors(y,p)
        if max(row,column)<=tolerance:
            return y,v,step
        mass=y.mean(0)
        diff=mass-p
        curvature=torch.diag(mass)-y.T@y/len(y)
        direction=torch.cat((torch.linalg.solve(curvature[:-1,:-1]+1e-10*identity,-diff[:-1]),p.new_zeros(1)))
        direction=direction/max(1.,float(direction.abs().max())/50.)
        slope=float(diff@direction)
        if not slope<0:
            break
        objective=float(torch.logsumexp(logits,dim=1).mean()-p@v)
        step_size=1.
        for _ in range(22):
            proposed=v+step_size*direction
            target=float(torch.logsumexp(kernel+proposed,dim=1).mean()-p@proposed)
            if target<=objective+1e-4*step_size*slope+1e-14:
                v=proposed
                break
            step_size*=.5
        else:
            break
    return None,v,step


@torch.no_grad()
def sinkhorn(cost,capacities,tau=.5,tolerance=1e-4,max_steps=500):
    """Return Y=N*Gamma with mean row mass 1 and column mean capacities."""
    p=capacities.detach().to(dtype=torch.float64)
    if p.ndim!=1 or cost.shape[1]!=len(p) or not bool(torch.isfinite(p).all() and (p>0).all()):
        raise ValueError('Expected positive finite capacities aligned with the cost')
    if tau<=0 or not bool(torch.isfinite(cost).all()):
        raise ValueError('Nonfinite transport cost or nonpositive temperature')
    p=p/p.sum()
    kernel=-cost.detach().to(torch.float64)/tau
    kernel=kernel-kernel.max(1,keepdim=True).values
    v=torch.zeros_like(p)
    logmass=(len(kernel)*p).log()
    newton_steps=0
    for iteration in range(1,max_steps+1):
        log_u=-torch.logsumexp(kernel+v,dim=1)
        v=logmass-torch.logsumexp(kernel+log_u[:,None],dim=0)
        if iteration%5==0 or iteration==max_steps:
            y=torch.softmax(kernel+v,dim=1)
            row,column=target_errors(y,p)
            if max(row,column)<=tolerance:
                return y,dict(sinkhorn_iterations=iteration,newton_steps=newton_steps,row_residual=row,
                              col_residual=column,solver_failed=False)
        if iteration==25 and len(p)>1:
            accelerated,v,newton_steps=_refine_dual(kernel,p,v,tolerance)
            if accelerated is not None:
                row,column=target_errors(accelerated,p)
                return accelerated,dict(sinkhorn_iterations=iteration,newton_steps=newton_steps,row_residual=row,
                                        col_residual=column,solver_failed=False)
    # Explicit safety fallback is feasible but is not an optimizer of the intended cost.
    # The training loop drops the cluster term for a failed iteration and records it.
    return p.expand(len(kernel),-1).clone(),dict(sinkhorn_iterations=max_steps,newton_steps=newton_steps,
                                               row_residual=row,col_residual=column,solver_failed=True)


def target_ce(logq,target):
    return -(target.detach().to(logq.dtype)*logq).sum(1).mean()


def objective(rec,cluster,strength):
    return rec if strength==0 else rec+strength*cluster
