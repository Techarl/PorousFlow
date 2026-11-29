"""Steady face-staggered Navier-Stokes reference on a fixed union of square pixels."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.ndimage import label
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "data/metadata/g7_reference_protocol.json"
P = json.loads(SPEC.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest_text(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def relative(x, reference):
    return float(np.linalg.norm(x-reference)/max(np.linalg.norm(reference), 1e-30))


class MAC:
    """Unknowns are interior normal velocities, open outlet velocities and cell pressures."""
    def __init__(self, solid, inlet):
        self.solid = solid
        nx, ny = self.shape = solid.shape
        labels, _ = label(~solid)
        if not ((set(labels[0]) & set(labels[-1])) - {0}):
            raise ValueError("no positive-aperture path")
        self.active = a = np.isin(labels, list((set(labels[0]) | set(labels[-1])) - {0}))
        self.inlet = inlet
        u_mask = np.zeros((nx+1, ny), bool)
        u_mask[1:-1] = a[:-1] & a[1:]
        u_mask[-1] = a[-1]
        v_mask = np.zeros((nx, ny+1), bool)
        v_mask[:, 1:-1] = a[:, :-1] & a[:, 1:]
        self.ids = []
        offset = 0
        for mask in (u_mask, v_mask, a):
            ids = np.full(mask.shape, -1, np.int32)
            ids[mask] = np.arange(offset, offset+mask.sum(), dtype=np.int32)
            self.ids.append(ids)
            offset += int(mask.sum())
        self.nv = offset - int(a.sum())
        self.volume = np.ones(offset)
        self.volume[self.ids[0][-1]] = .5
        self.volume[self.nv:] = 0
        self.b = np.zeros(offset)
        rows, cols, values = [], [], []
        def block(i, j, value):
            rows.append(i); cols.append(j); values.append(np.broadcast_to(value,i.shape))
        for component, ids in enumerate(self.ids[:2]):
            valid = ids >= 0
            x,y = np.nonzero(valid)
            own = ids[valid]
            halo = np.pad(ids, 1, constant_values=-1)
            diag = np.zeros(len(own))
            for dim in (0,1):
                for direction in (-1,1):
                    dx,dy = (direction,0) if dim==0 else (0,direction)
                    other = halo[x+1+dx,y+1+dy]
                    open_ = other >= 0
                    # At the outlet u lives on a half control volume.
                    weight = np.where((component==0)&(x==nx)&(dim==1),.5,1.)
                    block(own[open_],other[open_],-weight[open_])
                    diag += weight * np.where(open_ | (dim == component),1.,2.)
                    if component==0 and dim==0 and direction==1:
                        diag[x==nx] -= 1.  # pressure/normal stress outlet face
                    if component==0 and dim==0 and direction==-1:
                        is_inlet = x==1
                        self.b[own[is_inlet]] += inlet[y[is_inlet]]
            block(own,own,diag)
        ux,vy,pi = self.ids
        x,y = np.nonzero(a)
        p = pi[a]
        for face, sign in ((ux[x+1,y],1),(ux[x,y],-1),(vy[x,y+1],1),(vy[x,y],-1)):
            mask = face>=0
            block(p[mask],face[mask],sign)
            block(face[mask],p[mask],-sign)
        self.b[pi[0]] = inlet
        self.K = sparse.coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(offset,offset)).tocsc()
        self.unit_mass = self.volume[:self.nv]

    def fields(self, state):
        arrays = [np.zeros(index.shape) for index in self.ids]
        for arr,index in zip(arrays,self.ids):
            flags = index>=0
            arr[flags] = state[index[flags]]
        arrays[0][0]=self.inlet
        return arrays

    def inertia(self, state):
        u,v,_ = self.fields(state)
        nx,ny = self.shape
        out = np.zeros_like(state)
        # Conservative centered momentum flux at u/v dual-volume faces.
        # Fluxes on the solid normal faces vanish. At a blocked tangential
        # neighbour its mirror velocity makes the transported tangential value zero.
        ux,vy,_=self.ids
        for k,(w,ids) in enumerate(((u,ux),(v,vy))):
            x,y=np.nonzero(ids>=0)
            own=w[x,y]
            halo=np.pad(w,1)
            index=np.pad(ids,1,constant_values=-1)
            ans=np.zeros_like(own)
            for dim in (0,1):
                for sign in (-1,1):
                    dx,dy=(sign,0) if dim==0 else (0,sign)
                    nei=halo[x+dx+1,y+dy+1]
                    open_=index[x+dx+1,y+dy+1]>=0
                    if k==0 and dim==0 and sign==1:
                        nei=np.where(x==nx,own,nei)
                    interp=(own+nei)/2
                    if dim==k:
                        flux=interp**2
                    elif k==0:
                        j=y+(sign==1)
                        normal=(v[x-1,j]+v[np.minimum(x,nx-1),j])/2
                        flux=normal*interp*open_*np.where(x==nx,.5,1.)
                    else:
                        i=x+(sign==1)
                        normal=(u[i,y-1]+u[i,y])/2
                        flux=normal*interp*open_
                    ans+=sign*flux
            out[ids[x,y]]=ans
        return out

    def solve(self, U, h, *, restart=False):
        # Scale pressure internally by nu*U/h. Inertia enters only via cell Re.
        re=U*h/P["nu"]
        lu=splu(self.K,permc_spec="COLAMD",diag_pivot_thresh=0.1)
        x=lu.solve(self.b)
        initial=x.copy()
        trace=[]
        for _ in range(12):
            updated=lu.solve(self.b-re*self.inertia(x))
            change=relative(updated,x)
            x=updated
            residual=self.K@x+re*self.inertia(x)-self.b
            trace.append(dict(relative_update=change,momentum=float(abs(residual[:self.nv]).max()),
                              divergence=float(abs(residual[self.nv:]).max())))
            if change < 1e-10 and len(trace)>=2: break
        del lu
        transient=None
        if restart:
            # Actual backward Euler integration with inertia lagged; large time
            # step intentionally probes the stable slow mode around the fixed point.
            # Time unit H^2/nu; physical dt=10 H^2/nu, h^2/(nu dt) coefficient.
            step=h*h/(10*P["H"]**2)
            ts=splu(self.K+sparse.diags(self.volume*step,format="csc"),permc_spec="COLAMD",diag_pivot_thresh=.1)
            prev=x.copy()
            prev[:self.nv]*=.5
            transient=[]
            for _ in range(5):
                nxt=ts.solve(self.b+step*self.volume*prev-re*self.inertia(prev))
                transient.append(dict(relative_u_to_steady=relative(nxt[:self.nv],x[:self.nv]),relative_p_to_steady=relative(nxt[self.nv:],x[self.nv:])))
                prev=nxt
        return x,trace,transient,relative(initial[self.nv:],x[self.nv:])

def run(core, factor, U, *, analytic=False, restart=False):
    h0=P["H"]/len(core)
    h=h0/factor
    solid=np.pad(core,((len(core)//8,)*2,(0,0))).repeat(factor,0).repeat(factor,1)
    n=solid.shape[1]
    y=(np.arange(n)+.5)/n
    inlet=6*y*(1-y) if analytic else np.ones(n)
    t=time.perf_counter()
    mac=MAC(solid,inlet)
    x,trace,trans,creep=mac.solve(U,h,restart=restart)
    u,v,p=mac.fields(x)
    u*=U;v*=U;p*=P["nu"]*U/h
    q=u.sum(1)*h
    usedq=float(q[-1])
    gauge=p[37*n//32:39*n//32].mean()
    dp=float(p[n//32:3*n//32].mean()-gauge)
    pressure=np.where(mac.active,p-gauge,0.)
    vel=np.stack([.5*(u[1:]+u[:-1]),.5*(v[:,1:]+v[:,:-1])],axis=-1)
    def restrict(a):
        return a.reshape(a.shape[0]//factor,factor,a.shape[1]//factor,factor,*a.shape[2:]).mean((1,3))
    extent=float(abs(p[mac.active]).max()*3)
    mach=float(np.linalg.norm(vel,axis=2).max()*np.sqrt(3))
    spread=float(np.ptp(q)/q[0])
    out=dict(grid_xy=list(solid.shape),h=h,U=U,Q=usedq,Q_command=float(U*h*inlet.sum()),drop=dp,R=dp/usedq,
             Q_section_range_over_inlet=spread,mach=mach,equivalent_density_excursion=extent,trace=trace,
             stokes_vs_NS_pressure_rel=creep,backward_euler=trans,unknowns=len(x),wall_s=time.perf_counter()-t)
    valid=[0<dp,usedq>0,spread<1e-7,mach<.03,extent<.01,trace[-1]["momentum"]<1e-7,trace[-1]["divergence"]<1e-8,
           trace[-1]["relative_update"]<1e-8,trans is None or max(trans[-1].values())<1e-7]
    if analytic:
        mean_x=(np.arange(p.shape[0])+.5)*h
        # Both tap centers are 36 lattice lengths apart, independent of mesh.
        dp_exact=12*P["nu"]*U*(mean_x[37*n//32:39*n//32].mean()-mean_x[n//32:3*n//32].mean())/P["H"]**2
        p_exact=(mean_x[37*n//32:39*n//32].mean()-mean_x)*12*P["nu"]*U/P["H"]**2
        core_sl=slice(n//8,9*n//8)
        err=relative(pressure[core_sl],np.broadcast_to(p_exact[:,None],p.shape)[core_sl])
        out.update(analytic_dp=dp_exact,analytic_R_relative=abs((dp/usedq)/(dp_exact/(U*P["H"]))-1),analytic_core_relative_L2=err)
        valid += [out["analytic_R_relative"]<.01, err<.01]
    out["status"]="passed" if all(valid) else "gates_failed"
    arrays=dict(pressure=restrict(pressure),active=mac.active[::factor,::factor],solid=solid[::factor,::factor],
                velocity=restrict(vel),Q_faces=q,pressure_ungauged_outlet_mean=gauge)
    return arrays,out
