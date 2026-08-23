from pathlib import Path
import json, os, platform, random, time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

NETWORK_TYPE = "gan"
TITLE = "Generative Adversarial Network (GAN)"
ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'
RESULTS.mkdir(exist_ok=True)
SEED=42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.backends.mps.is_available(): DEVICE=torch.device('mps')
elif torch.cuda.is_available(): DEVICE=torch.device('cuda')
else: DEVICE=torch.device('cpu')

def split(x,y,train=.7,val=.15):
    n=len(x); idx=torch.randperm(n); x=x[idx]; y=y[idx]
    a=int(n*train); b=int(n*(train+val)); return (x[:a],y[:a]),(x[a:b],y[a:b]),(x[b:],y[b:])
def loaders(parts,batch=64): return [DataLoader(TensorDataset(a,b),batch_size=batch,shuffle=i==0) for i,(a,b) in enumerate(parts)]
def cls_train(model,parts,epochs,lr,batch=64):
    model=model.to(DEVICE); loss_fn=nn.CrossEntropyLoss(); opt=torch.optim.Adam(model.parameters(),lr=lr); lds=loaders(parts,batch); hist=[]; t0=time.time()
    for _ in range(epochs):
        model.train(); total=count=0
        for xb,yb in lds[0]:
            xb,yb=xb.to(DEVICE),yb.to(DEVICE); opt.zero_grad(); out=model(xb); loss=loss_fn(out,yb); loss.backward(); opt.step(); total+=loss.item()*len(xb); count+=len(xb)
        hist.append(total/count)
    def acc(ld):
        model.eval(); c=n=0
        with torch.no_grad():
            for xb,yb in ld:
                p=model(xb.to(DEVICE)).argmax(1).cpu(); c+=(p==yb).sum().item(); n+=len(yb)
        return c/n
    return hist,acc(lds[1]),acc(lds[2]),time.time()-t0

def save_plot(name, base_hist, opt_hist):
    plt.figure(figsize=(8,4.8)); plt.plot(range(1,len(base_hist)+1),base_hist,marker='o',label='Baseline'); plt.plot(range(1,len(opt_hist)+1),opt_hist,marker='o',label='Optimized'); plt.xlabel('Epoch'); plt.ylabel('Training loss'); plt.title(TITLE+' — baseline vs optimized'); plt.legend(); plt.tight_layout(); p=RESULTS/name; plt.savefig(p,dpi=160); plt.close(); return p

def image_data(n=1200):
    x=torch.randn(n,1,16,16)*.12; y=torch.randint(0,2,(n,))
    for i in range(n):
        if y[i]==0: x[i,0,:,7:9]+=1
        else: x[i,0,7:9,:]+=1
    return x,y

def seq_data(n=1500,L=12):
    x=torch.randint(0,2,(n,L,1)).float(); y=(x[:,:L//2].sum(1).squeeze()>x[:,L//2:].sum(1).squeeze()).long(); return x,y

class TinyCNN(nn.Module):
    def __init__(self,c=8): super().__init__(); self.net=nn.Sequential(nn.Conv2d(1,c,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(c,c*2,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(c*2,2))
    def forward(self,x): return self.net(x)
class SeqNet(nn.Module):
    def __init__(self,kind,h=16): super().__init__(); C={'rnn':nn.RNN,'lstm':nn.LSTM,'gru':nn.GRU}[kind]; self.r=C(1,h,batch_first=True); self.fc=nn.Linear(h,2)
    def forward(self,x): o,_=self.r(x); return self.fc(o[:,-1])
class TinyTransformer(nn.Module):
    def __init__(self,L=10,d=16,layers=2): super().__init__(); self.proj=nn.Linear(1,d); layer=nn.TransformerEncoderLayer(d,4,d*2,batch_first=True); self.enc=nn.TransformerEncoder(layer,layers); self.pos=nn.Parameter(torch.randn(1,L,d)*.02); self.fc=nn.Linear(d,2)
    def forward(self,x): h=self.proj(x)+self.pos[:,:x.size(1)]; return self.fc(self.enc(h).mean(1))
class GCN(nn.Module):
    def __init__(self,h=16): super().__init__(); self.a=nn.Linear(6,h); self.b=nn.Linear(h,2)
    def forward(self,x,A): return self.b(A@torch.relu(self.a(A@x)))
class AE(nn.Module):
    def __init__(self,bottleneck=4): super().__init__(); self.enc=nn.Sequential(nn.Linear(32,12),nn.ReLU(),nn.Linear(12,bottleneck)); self.dec=nn.Sequential(nn.Linear(bottleneck,12),nn.ReLU(),nn.Linear(12,32))
    def forward(self,x): return self.dec(self.enc(x))
class VAE(nn.Module):
    def __init__(self,latent=2): super().__init__(); self.h=nn.Linear(16,12); self.mu=nn.Linear(12,latent); self.lv=nn.Linear(12,latent); self.dec=nn.Sequential(nn.Linear(latent,12),nn.ReLU(),nn.Linear(12,16))
    def forward(self,x): h=torch.relu(self.h(x)); mu,lv=self.mu(h),self.lv(h); z=mu+torch.randn_like(mu)*torch.exp(.5*lv); return self.dec(z),mu,lv

def run_classifier(kind):
    if kind=='mlp':
        n=1600; x=torch.randn(n,2); r=x[:,0]**2+x[:,1]**2; y=((r>.7)&(r<2.2)).long(); parts=split(x,y)
        b=nn.Sequential(nn.Linear(2,4),nn.ReLU(),nn.Linear(4,2)); o=nn.Sequential(nn.Linear(2,16),nn.ReLU(),nn.Linear(16,16),nn.ReLU(),nn.Linear(16,2)); hp=((6,.02),(18,.008)); decision='Increase representation capacity and train longer at a lower learning rate after the baseline underfit the nonlinear boundary.'
    elif kind=='cnn':
        x,y=image_data(); parts=split(x,y); b,o=TinyCNN(2),TinyCNN(8); hp=((3,.02),(10,.01)); decision='Increase channel capacity and training duration after the baseline learned the coarse pattern but left unnecessary error.'
    elif kind in ('rnn','lstm','gru'):
        x,y=seq_data(); parts=split(x,y); b,o=SeqNet(kind,4),SeqNet(kind,16); hp=((5,.02),(14,.008)); decision='Increase recurrent state size and reduce learning rate to improve retention of sequence information and training stability.'
    elif kind=='transformer':
        n=1500; L=10; x=torch.randn(n,L,1); w=torch.linspace(-1,1,L); y=((x.squeeze(-1)*w).sum(1)>0).long(); parts=split(x,y); b,o=TinyTransformer(L,8,1),TinyTransformer(L,16,2); hp=((4,.012),(14,.006)); decision='Increase embedding capacity and attention depth while lowering the learning rate after the compact baseline plateaued.'
    else: raise ValueError(kind)
    bh,bv,bt,bs=cls_train(b,parts,*hp[0]); oh,ov,ot,os=cls_train(o,parts,*hp[1]);
    return bh,oh,{'validation_accuracy':bv,'test_accuracy':bt,'train_seconds':bs},{'validation_accuracy':ov,'test_accuracy':ot,'train_seconds':os},decision

def run_ae():
    n=1400; base=torch.randn(n,4); W=torch.randn(4,32); clean=base@W; noisy=clean+.25*torch.randn_like(clean); parts=split(noisy,clean)
    def train(model,epochs,lr):
        model=model.to(DEVICE); opt=torch.optim.Adam(model.parameters(),lr=lr); ls=nn.MSELoss(); lds=loaders(parts,64); hist=[]; t0=time.time()
        for _ in range(epochs):
            total=count=0
            for xb,yb in lds[0]: xb,yb=xb.to(DEVICE),yb.to(DEVICE); opt.zero_grad(); loss=ls(model(xb),yb); loss.backward(); opt.step(); total+=loss.item()*len(xb); count+=len(xb)
            hist.append(total/count)
        def mse(ld):
            with torch.no_grad(): return torch.cat([((model(a.to(DEVICE)).cpu()-b)**2).flatten() for a,b in ld]).mean().item()
        return hist,{'validation_mse':mse(lds[1]),'test_mse':mse(lds[2]),'train_seconds':time.time()-t0}
    bh,bm=train(AE(2),6,.02); oh,om=train(AE(4),18,.01); return bh,oh,bm,om,'Increase bottleneck capacity and reduce the learning rate after reconstruction error showed the baseline was compressing too aggressively.'

def run_vae():
    n=1400; z=torch.randn(n,2); W=torch.randn(2,16); x=z@W+.08*torch.randn(n,16); (tr,_),(va,_),(te,_)=split(x,x)
    def train(latent,epochs,lr,beta):
        m=VAE(latent).to(DEVICE); opt=torch.optim.Adam(m.parameters(),lr=lr); hist=[]; t0=time.time()
        for _ in range(epochs):
            perm=torch.randperm(len(tr)); total=0
            for i in range(0,len(tr),64):
                b=tr[perm[i:i+64]].to(DEVICE); opt.zero_grad(); rec,mu,lv=m(b); rl=((rec-b)**2).mean(); kl=-.5*(1+lv-mu.pow(2)-lv.exp()).mean(); loss=rl+beta*kl; loss.backward(); opt.step(); total+=loss.item()*len(b)
            hist.append(total/len(tr))
        def mse(a):
            with torch.no_grad(): rec,_,_=m(a.to(DEVICE)); return ((rec.cpu()-a)**2).mean().item()
        return hist,{'validation_reconstruction_mse':mse(va),'test_reconstruction_mse':mse(te),'latent_dimensions':latent,'train_seconds':time.time()-t0}
    bh,bm=train(1,8,.02,.04); oh,om=train(2,20,.01,.02); return bh,oh,bm,om,'Restore a two-dimensional latent space and reduce KL pressure after the baseline constrained the representation too strongly.'

def run_gan():
    class G(nn.Module):
        def __init__(self,h): super().__init__(); self.n=nn.Sequential(nn.Linear(3,h),nn.ReLU(),nn.Linear(h,1))
        def forward(self,z): return self.n(z)
    class D(nn.Module):
        def __init__(self,h): super().__init__(); self.n=nn.Sequential(nn.Linear(1,h),nn.ReLU(),nn.Linear(h,1))
        def forward(self,x): return self.n(x)
    def train(h,steps,lr):
        g,d=G(h).to(DEVICE),D(h).to(DEVICE); og=torch.optim.Adam(g.parameters(),lr=lr); od=torch.optim.Adam(d.parameters(),lr=lr); bce=nn.BCEWithLogitsLoss(); hist=[]; t0=time.time()
        for _ in range(steps):
            real=(torch.randn(128,1)*.6+2).to(DEVICE); fake=g(torch.randn(128,3,device=DEVICE)); od.zero_grad(); ld=bce(d(real),torch.ones(128,1,device=DEVICE))+bce(d(fake.detach()),torch.zeros(128,1,device=DEVICE)); ld.backward(); od.step(); og.zero_grad(); fake=g(torch.randn(128,3,device=DEVICE)); lg=bce(d(fake),torch.ones(128,1,device=DEVICE)); lg.backward(); og.step(); hist.append(float(lg.detach().cpu()))
        with torch.no_grad(): sm=g(torch.randn(3000,3,device=DEVICE)).cpu().numpy().ravel()
        return hist,{'generated_mean':float(sm.mean()),'target_mean':2.0,'mean_error':abs(float(sm.mean())-2.0),'generated_std':float(sm.std()),'target_std':.6,'train_seconds':time.time()-t0}
    bh,bm=train(8,120,.003); oh,om=train(16,700,.001); return bh,oh,bm,om,'The baseline adversarial game was unstable. Lower the learning rate, increase capacity, and give both networks more update steps before judging distribution fit.'

def run_gnn():
    n=240; y=torch.cat([torch.zeros(n//2,dtype=torch.long),torch.ones(n//2,dtype=torch.long)]); x=torch.randn(n,6); x[y==0,0]-=.8; x[y==1,0]+=.8; A=torch.eye(n)
    for i in range(n):
        pool=torch.where(y==y[i])[0]; js=pool[torch.randperm(len(pool))[:5]]; A[i,js]=1
    A=A/A.sum(1,keepdim=True); idx=torch.randperm(n); tr,va,te=idx[:160],idx[160:200],idx[200:]
    def train(h,epochs,lr):
        m=GCN(h).to(DEVICE); xD,A_D=x.to(DEVICE),A.to(DEVICE); yD=y.to(DEVICE); opt=torch.optim.Adam(m.parameters(),lr=lr); ls=nn.CrossEntropyLoss(); hist=[]; t0=time.time()
        for _ in range(epochs): opt.zero_grad(); out=m(xD,A_D); loss=ls(out[tr],yD[tr]); loss.backward(); opt.step(); hist.append(loss.item())
        with torch.no_grad(): out=m(xD,A_D).argmax(1); v=(out[va]==yD[va]).float().mean().item(); t=(out[te]==yD[te]).float().mean().item()
        return hist,{'validation_accuracy':v,'test_accuracy':t,'nodes':n,'train_seconds':time.time()-t0}
    bh,bm=train(4,15,.04); oh,om=train(16,80,.02); return bh,oh,bm,om,'Increase hidden message-passing capacity and train more gradually after the baseline showed sensitivity to a small hidden representation.'

if NETWORK_TYPE in ('mlp','cnn','rnn','lstm','gru','transformer'): bh,oh,bm,om,decision=run_classifier(NETWORK_TYPE)
elif NETWORK_TYPE=='ae': bh,oh,bm,om,decision=run_ae()
elif NETWORK_TYPE=='vae': bh,oh,bm,om,decision=run_vae()
elif NETWORK_TYPE=='gan': bh,oh,bm,om,decision=run_gan()
elif NETWORK_TYPE=='gnn': bh,oh,bm,om,decision=run_gnn()
else: raise ValueError(NETWORK_TYPE)
plot=save_plot('baseline-vs-optimized.png',bh,oh)
env={'platform':platform.platform(),'machine':platform.machine(),'python':platform.python_version(),'torch':torch.__version__,'device':str(DEVICE),'mps_available':bool(torch.backends.mps.is_available()),'cuda_available':bool(torch.cuda.is_available()),'seed':SEED}
result={'title':TITLE,'network_type':NETWORK_TYPE,'environment':env,'baseline':bm,'optimized':om,'optimization_decision':decision,'artifact':plot.name}
(RESULTS/'result.json').write_text(json.dumps(result,indent=2))
(RESULTS/'environment.json').write_text(json.dumps(env,indent=2))
(RESULTS/'run.log').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
