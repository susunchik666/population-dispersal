"""Print edition of the computed plots, with line and marker encodings."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

F=Path('print')
F.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'DejaVu Serif','font.size':12,'axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.8,'legend.frameon':False,'legend.fontsize':10,
    'mathtext.fontset':'cm','pdf.fonttype':42,'lines.linewidth':1.9})
def read(name):
    return np.genfromtxt('results/'+name+'.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
def load(name):
    return np.load('results/'+name+'.npz')
def axes(xlabel,ylabel):
    f,a=plt.subplots(figsize=(6.3,3.8),layout='constrained')
    a.set(xlabel=xlabel,ylabel=ylabel)
    return a
def save(name):
    plt.savefig(F/(name+'.pdf'))
    plt.close()
mean=r'Mean release $\bar{s}$'
A=r'Endpoint difference $A$'
B=r'First coefficient $X_1(0)$'
ref=np.genfromtxt('lab1a_1b_reference_profiles.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
for title in ['strip','profiles']:
    a=axes(mean,A) if title=='strip' else axes(r'Position $x$',r'Density $n(x)$')
    for name,ls,c in [('west','-','k'),('east','--','k'),('homogeneous',':','0.35')]:
        if title=='strip':
            if name=='homogeneous':
                a.axhline(0,ls=ls,color=c,label='Uniform')
            else:
                d=read('strip_'+name)
                a.plot(d['mean'],d['A'],ls,color=c,label=name.title())
        else:
            d=ref[(ref['s_bar']==.195)&(ref['branch']==name)]
            a.plot(d['x'],d['n'],ls,color=c,label=name.title() if name!='homogeneous' else 'Uniform')
    if title=='strip':
        a.set_xlim(0,.279)
        a.axvline(.195,lw=.8,color='.55')
        a.scatter([.237294],[0],color='k')
        a.annotate('0.237294',(.237294,0),(.204,.55),arrowprops={'arrowstyle':'->'})
    else:
        a.set_xticks([0,np.pi/2,np.pi],['0',r'$\pi/2$',r'$\pi$'])
    a.legend(loc='lower center',bbox_to_anchor=(.5,.99),ncol=3)
    save(title)

D=load('branches')
for key in ['bias','fold']:
    a=axes(mean,A if key=='bias' else B)
    if key=='bias':
        a.axhline(0,color='.65',lw=1.4)
        for name in ['east','west']:
            d=read('uniform_'+name)
            a.plot(d['s_bar'],d['A'],color='.65',lw=1.4)
        a.set_xlim(.17,.279)
    else:
        for k in ['strip','north','south']:
            v=D[k]
            a.plot(v[:,-1],v[:,1],c='.65',lw=1.4)
        a.set_xlim(.093,.158)
    for tag,marker in [('plus','o'),('minus','s')]:
        for kind,ls in [('connected','-'),('detached','--')]:
            if key=='bias':
                d=read('diagram_'+tag+'_'+kind)
                x,y=d['s_bar'],d['A']
            else:
                v=load(tag)[kind]
                x,y=v[:,-1],v[:,1]
            a.plot(x,y,ls,color='k',marker=marker,mfc='white',ms=4,markevery=8)
        if key=='bias':
            row=read('folds')[0 if tag=='plus' else 1]
            xy=row['s_bar'],row['A']
        else:
            v=load(tag)['fold']
            xy=v[-1],v[1]
        a.scatter(*xy,marker='x',s=70,c='k',zorder=5)
    a.legend([Line2D([],[],c='.65'),Line2D([],[],c='k',marker='o',mfc='white'),
              Line2D([],[],c='k',marker='s',mfc='white')],['Uniform','Positive bias','Negative bias'],
             ncol=3,loc='lower center',bbox_to_anchor=(.5,.99))
    save(key)
for key in ['route','select']:
    a=axes('Continuation step',A if key=='route' else B)
    for i,name in enumerate(['route_plus','route_minus'] if key=='route' else ['north2','south2']):
        d=read(name)
        a.plot(d['A' if key=='route' else 'X1'],['-','--'][i],c='k',label=['Positive bias','Negative bias'][i])
    for j in ([40,80] if key=='route' else [20,150]):
        a.axvline(j,color='.5',lw=1,ls=':')
    a.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,.99))
    save(key)
for key in ['branches','control']:
    a=axes(mean,B)
    d=load(key)
    for k,ls in zip(['strip','north','south'],[':','-','--']):
        v=d[k]
        a.plot(v[:,-1],v[:,1],ls,color='k',label=k.title())
    a.set_xlim(.093,.158)
    a.scatter(d['bp'][-1],0,c='k')
    a.annotate(f"{d['bp'][-1]:.6f}",(d['bp'][-1],0),(.132,.085),arrowprops={'arrowstyle':'->'})
    a.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,.99))
    save(key)
m=load('maps')
fig,axs=plt.subplots(1,3,figsize=(12,4.05),layout='constrained')
for ax,k,t in zip(axs,['strip','north','south'],['(a) Strip','(b) Northern branch','(c) Southern branch']):
    n=m[k+'4'].T
    im=ax.imshow(n,origin='lower',extent=(0,np.pi,0,m['y'][-1]),vmin=.45,vmax=1.41,cmap='Greys')
    ax.contour(m['x'],m['y'],n,[1],colors='white',linewidths=2)
    ax.set_xticks([0,np.pi/2,np.pi],['West',r'$\pi/2$','East'])
    ax.set_yticks([0,m['y'][-1]],['South','North'] if k=='strip' else ['',''])
    ax.set_title(t,fontsize=13)
fig.colorbar(im,ax=axs,label=r'Density $n$',shrink=.88)
save('maps')
