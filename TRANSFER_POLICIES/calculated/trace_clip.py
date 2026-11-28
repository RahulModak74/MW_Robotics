import numpy as np, replay, wbc, mujoco, os, sys, json
sys.path.insert(0,'.')
cfg=json.loads(sys.argv[1]); clip=sys.argv[2]; N=int(sys.argv[3]); every=int(sys.argv[4]) if len(sys.argv)>4 else 6
m=mujoco.MjModel.from_binary_path(replay.MODEL); d=mujoco.MjData(m); dt=mujoco.MjData(m)
X=np.load(os.path.join(replay.DATA,f"{clip}_x.npy")); QP=np.load(os.path.join(replay.DATA,f"{clip}_qpos.npz"))["qpos"].astype(float)
d.qpos[:]=QP[0]; d.qvel[:]=0; d.qvel[6:35]=X[0,29:58]; mujoco.mj_forward(m,d)
G,mdt=replay.ref_bodies(clip); d0=mujoco.MjData(m); d0.qpos[:]=QP[0]; mujoco.mj_kinematics(m,d0); off=d0.xpos[1,:2]-G[0,0,:2]
w=wbc.make(cfg); prev=np.zeros(29); lf,rf=m.body("left_ankle_roll_link").id,m.body("right_ankle_roll_link").id
def fpitch(b): R=d.xmat[b].reshape(3,3); return np.degrees(np.arctan2(-R[2,0],R[2,2]))
def tcon(dd):
    return [ (dd.xpos[b]+dd.xmat[b].reshape(3,3)@np.array([0.039,0,-0.035]))[2]<0.03 for b in (lf,rf)]
for k in range(min(N,len(X))):
    x=replay.obs(m,d,X[k],prev); a,tau=w.act(x); prev=w.offset+w.scale*a; d.ctrl[:]=prev
    f=k*0.02/mdt; i0=min(int(f),len(G)-2); al=min(f-i0,1); R=(1-al)*G[i0]+al*G[i0+1]; R=R.copy(); R[:,:2]+=off
    e=np.linalg.norm(d.xpos[1:34]-R,axis=1).mean()
    if k%every==0 or e>0.5:
        dt.qpos[:]=QP[k]; mujoco.mj_kinematics(m,dt)
        sc=np.mean([d.xpos[b]+d.xmat[b].reshape(3,3)@np.array([0.039,0,-0.035]) for b in (lf,rf)],0)
        Rl=d.xmat[lf].reshape(3,3); fwd=Rl[:2,0]/np.linalg.norm(Rl[:2,0])
        print(f"{k:3d} err {e:.3f} comfwd {(d.subtree_com[1][:2]-sc[:2])@fwd:+.3f} footpitch L{fpitch(lf):+5.1f} R{fpitch(rf):+5.1f} pel z {d.qpos[2]:.2f} teach {QP[k,2]:.2f} | ours st {np.array(w.last['stance']).astype(int)} teacher ct {np.array(tcon(dt)).astype(int)} move {w.last.get('move','-')} xi {np.round(w.last['xi'],2)} wres {w.last['wres']:.0f} sb {w.last_sb:.2f}")
    if e>0.5: break
    for _ in range(20): mujoco.mj_step(m,d)
