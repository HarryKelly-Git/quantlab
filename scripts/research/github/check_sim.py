import numpy as np, sim, time
base=dict(roi={},stoploss=-.99,tf=60,trailing=False,tpos=None,toff=0,tonly=False,use_exit=True,profit_only=False,profit_off=0,ignore_roi=False)
def mk(px): # flat 1-min path helper
    c=np.array(px,float); o=np.r_[c[0],c[:-1]]; return o,np.maximum(o,c),np.minimum(o,c),c
N=2880; p=np.full(N,100.); p[1500:]=np.linspace(100,120,N-1500); d=mk(p); en=np.zeros(48,bool); ex=np.zeros(48,bool); en[24]=1; ex[40]=1
E,t,w,h,tr,rs=sim.run(en,ex,base,cost=0,data=d,start=1440); assert t==1 and tr[0][0]==25*60 and tr[0][1]==41*60 and abs(tr[0][2]-(d[0][41*60]/100-1))<1e-12
E,t,*_,tr,rs=sim.run(en,ex,{**base,'roi':{'0':.05}},cost=.003,data=d,start=1440); assert rs[2]==1 and abs(tr[0][2]-.05)<1e-9
q=p.copy(); q[1500:]=np.linspace(100,80,N-1500); E,t,*_,tr,rs=sim.run(en,ex,{**base,'stoploss':-.1},cost=0,data=mk(q),start=1440); assert rs[1]==1 and abs(tr[0][2]+.1)<1e-9
q=p.copy(); q[1500:2000]=np.linspace(100,110,500); q[2000:]=np.linspace(110,90,N-2000); E,t,*_,tr,rs=sim.run(en,ex*0>0,{**base,'trailing':True,'tpos':.02,'toff':.05,'tonly':True},cost=0,data=mk(q),start=1440); assert abs(tr[0][2]-(110*.98/100-1))<1e-9,tr
ho=np.ones(70128,bool); t=time.time(); E,n,*_=sim.run(ho,~ho,base,cost=.003); print('hold',sim.stats(E),n,time.time()-t); assert abs(E[-1]-sim.mc[-1]/sim.mo[sim.START]*.997**2)<1e-9
print('simulator checks pass')
