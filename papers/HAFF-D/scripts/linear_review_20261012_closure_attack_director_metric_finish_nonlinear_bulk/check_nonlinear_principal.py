"""Actual exact-action Hessians, nonzero director boosts, and JT trace."""
import json
import numpy as np
import sympy as s

a,b,d,e,f,g,h,i,j,v,ga,sg,g1,g2=s.symbols('a b d e f g h i j v gamma sigma g1 g2',real=True)
Kt=s.Matrix([[a,b],[b,d]]); Ktx=s.Matrix([[e,f],[f,g]]); Kx=s.Matrix([[h,i],[i,j]])
G=s.Matrix([g1,g2]); A=s.zeros(5); H=s.zeros(5)
A[:2,:2]=Kt.inv()*Ktx; A[:2,2:4]=Kt.inv()*Kx; A[:2,4:]=-Kt.inv()*G
A[2:4,:2]=-s.eye(2); A[4,2:4]=ga*sg*G.T; A[4,4]=sg*v
H[:2,:2]=Kt; H[2:4,2:4]=-Kx; H[2:4,4:]=G; H[4:,2:4]=G.T; H[4,4]=v/ga
assert (H*A-(H*A).T).applyfunc(s.simplify)==s.zeros(5)
for sign in (-1,1):
  for ep in (-1,1):
    M=(H+ep*H*A).subs(sg,sign)
    actual=(M[:4,:4]-M[:4,4:]*M[4:,4:].inv()*M[4:,:4]).applyfunc(s.simplify)
    S=-Kx-ga/v*G*G.T
    R=Kt+ep*Ktx-ga/(v*(1+ep*sign*v))*G*G.T
    expected=R.row_join(-ep*S).col_join((-ep*S).row_join(S))
    assert (actual-expected).applyfunc(s.simplify)==s.zeros(4)
    assert (R-S-Kt-Kx-ep*Ktx-ep*ga*sign/(1+ep*sign*v)*G*G.T).applyfunc(s.simplify)==s.zeros(2)

# Exact nonzero-eta light identity from the ACTUAL local counterterm Hessian.
u,vv,bb=s.symbols('u v0 b0',real=True)
den=1-vv*vv*u*u
Ns=vv*(1-u*u)/den; bs=(vv*vv-1)*u/den
Nv=s.diff(Ns,vv); Ne=(1-u*u)*s.diff(Ns,u)
bv=s.diff(bs,vv); be=(1-u*u)*s.diff(bs,u)
wv=-vv*u*u/den; we=u*(1-vv*vv)/den
wt=s.Matrix([wv*bb,we,1]); nx=s.Matrix([Nv*bb,Ne,0]); bx=s.Matrix([bv*bb,be,0])
at=wt; ax=-bs*wt-bx
Ktt=-2*ga/Ns*at*at.T
Ktx=-2*ga/Ns*(at*ax.T+ax*at.T)
Kxx=-2*ga/Ns*ax*ax.T+2*ga*Ns*wt*wt.T+2*ga*(nx*wt.T+wt*nx.T)
for ll in (-1,1):
    gauge=s.Matrix([0,ll,1])
    left=(Ktt-ll*Ktx+Kxx)*gauge
    right=s.zeros(3,1)
    for ss in (-1,1):
        hh=(vv+ss*u)/(1+ss*u*vv)
        gh=s.Matrix([bb*(1-u*u)/(1+ss*u*vv)**2,
                     ss*(1-vv*vv)*(1-u*u)/(1+ss*u*vv)**2,0])
        right += ga*ss*gh*gh[1]*ll/(ll-ss*hh)
    assert (left-right).applyfunc(s.factor)==s.zeros(3,1)

rows=[]
for eta in (-.2,0.,.2):
 for pump in (-.1,0.,.1):
  for bchi in (0.,.5,1.):
    mass=np.array([2.,2.]); bare=np.array([.49,.36])
    ch=np.cosh(eta); sh=np.sinh(eta); u=np.tanh(eta)
    kt=np.zeros((3,3)); ktx=np.zeros((3,3)); kx=np.zeros((3,3))
    kt[0,0]=mass[0]*(ch*ch-bare[0]*sh*sh)
    ktx[0,0]=2*mass[0]*(1-bare[0])*ch*sh
    kx[0,0]=mass[0]*(sh*sh-bare[0]*ch*ch)
    tu=np.array([0.,ch,sh]); xu=np.array([0.,sh,ch]); tv=xu; xv=tu
    kt+=mass[1]*(np.outer(tu,tu)-bare[1]*np.outer(tv,tv))
    ktx+=mass[1]*(np.outer(tu,xu)+np.outer(xu,tu)-bare[1]*(np.outer(tv,xv)+np.outer(xv,tv)))
    kx+=mass[1]*(np.outer(xu,xu)-bare[1]*np.outer(xv,xv))
    sectors=[(.5-pump,-bchi,.5),(.5+pump,bchi,.5)]+[(.5,0.,1.) for _ in range(3)]
    blocks=[]
    for vv,bb,cc in sectors:
      gam=cc/(24*np.pi); den=1-vv*vv*u*u
      N=vv*(1-u*u)/den; bet=(vv*vv-1)*u/den
      Nv=(1-u*u)*(1+vv*vv*u*u)/den**2
      Ne=-2*vv*u*(1-vv*vv)*(1-u*u)/den**2
      bv=2*vv*u*(1-u*u)/den**2
      be=(vv*vv-1)*(1-u*u)*(1+vv*vv*u*u)/den**2
      wv=-vv*u*u/den; we=u*(1-vv*vv)/den
      wt=np.array([wv*bb,we,1.]); nx=np.array([Nv*bb,Ne,0.])
      bx=np.array([bv*bb,be,0.]); at=wt; ax=-bet*wt-bx
      kt+=-2*gam/N*np.outer(at,at)
      ktx+=-2*gam/N*(np.outer(at,ax)+np.outer(ax,at))
      kx+=-2*gam/N*np.outer(ax,ax)+2*gam*N*np.outer(wt,wt)+2*gam*(np.outer(nx,wt)+np.outer(wt,nx))
      for sig in (-1,1):
        hv=(vv+sig*u)/(1+sig*u*vv)
        gh=np.array([bb*(1-u*u)/(1+sig*u*vv)**2,
                     sig*(1-vv*vv)*(1-u*u)/(1+sig*u*vv)**2])
        blocks.append((sig,hv,gh,gam))
    n=4+len(blocks); Am=np.zeros((n,n)); Hm=np.zeros((n,n)); inv=np.linalg.inv(kt[:2,:2])
    Am[:2,:2]=inv@ktx[:2,:2]; Am[:2,2:4]=inv@kx[:2,:2]; Am[2:4,:2]=-np.eye(2)
    Hm[:2,:2]=kt[:2,:2]; Hm[2:4,2:4]=-kx[:2,:2]
    for jj,(sig,hv,gh,gam) in enumerate(blocks,start=4):
      Am[:2,jj]=-inv@gh; Am[jj,2:4]=gam*sig*gh; Am[jj,jj]=sig*hv
      Hm[2:4,jj]=gh; Hm[jj,2:4]=gh; Hm[jj,jj]=hv/gam
    HA=Hm@Am
    assert max(abs(HA-HA.T).flat)<1e-12
    margin=min(np.linalg.eigvalsh(z).min() for z in (Hm,Hm+HA,Hm-HA))
    assert margin>0
    Ar=np.array([[0.,-1.],[-1.,0.]])
    B=np.zeros((n,2)); B[:2,0]=inv@ktx[:2,2]; B[:2,1]=inv@(kt[:2,2]+kx[:2,2])
    M=np.block([[Am,B],[np.zeros((2,n)),Ar]])
    # Full physical trace EL_rho=-K_rhot qtt-K_rhotx qtx-K_rhox qxx.
    L=kt[2,:2]@M[:2,:]
    L[:2]-=ktx[2,:2]; L[2:4]-=kx[2,:2]
    L[n]-=ktx[2,2]; L[n+1]-=kt[2,2]+kx[2,2]
    light=[]
    for ll in (-1,1):
      w=np.zeros(n+2); w[1]=-1; w[3]=ll; w[n]=-ll; w[n+1]=1
      for jj,(sig,hv,gh,gam) in enumerate(blocks,start=4):
        w[jj]=gam*sig*gh[1]*ll/(ll-sig*hv)
      residual=float(max(abs(M@w-ll*w)))
      residue=float(abs(L@w))
      assert residual<1e-10 and residue<1e-10
      light.append((residual,residue))
    X=np.linalg.solve(np.kron(Ar.T,np.eye(n))-np.kron(np.eye(2),Am),B.flatten(order='F')).reshape((n,2),order='F')
    F=np.zeros((2,n+2)); F[0]=L
    Sy=np.kron(M.T,np.eye(2))-np.kron(np.eye(n+2),Ar)
    Y=np.linalg.lstsq(Sy,F.flatten(order='F'),rcond=None)[0].reshape((2,n+2),order='F')
    Tm=np.block([[np.eye(n),X],[np.zeros((2,n)),np.eye(2)]])
    Ti=np.linalg.inv(Tm)
    HM=Ti.T@np.block([[Hm,np.zeros((n,2))],[np.zeros((2,n)),np.eye(2)]])@Ti
    Tf=np.block([[np.eye(n+2),np.zeros((n+2,2))],[Y,np.eye(2)]])
    Fi=np.linalg.inv(Tf)
    Hf=Fi.T@np.block([[HM,np.zeros((n+2,2))],[np.zeros((2,n+2)),np.eye(2)]])@Fi
    Af=np.block([[M,np.zeros((n+2,2))],[F,Ar]])
    assert max(abs(Hf@Af-(Hf@Af).T).flat)<1e-9
    assert np.linalg.eigvalsh(Hf).min()>0
    rows.append(dict(eta=eta,pump=pump,b=bchi,matter_margin=float(margin),
         matter_speed=float(max(abs(np.linalg.eigvals(Am)))),
         full_H_min=float(np.linalg.eigvalsh(Hf).min()),
         light_eigen_residual=max(z[0] for z in light),light_trace_residue=max(z[1] for z in light)))
print(json.dumps(dict(exact_general_hessian_HA_symmetry=True,
  exact_general_hessian_Schur=True,exact_nonzero_boost_quantum_light_identity=True,
  all_spectators=True,cases=len(rows),
  minimum_matter_margin=min(z['matter_margin'] for z in rows),
  maximum_matter_speed=max(z['matter_speed'] for z in rows),
  minimum_full_H=min(z['full_H_min'] for z in rows),
  maximum_light_eigen_residual=max(z['light_eigen_residual'] for z in rows),
  maximum_light_trace_residue=max(z['light_trace_residue'] for z in rows),rows=rows),indent=2))
