"""Publication figures. All curves and maps come from the current run."""
import numpy as np
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

F=Path('figures')
F.mkdir(exist_ok=True)
T,O,I,G='#00796F','#C35028','#172F43','#657785'
mpl.rcParams.update({'font.size':13,'axes.spines.top':False,'axes.spines.right':False,
    'text.color':I,'axes.labelcolor':I,'axes.edgecolor':G,'xtick.color':I,'ytick.color':I,
    'lines.linewidth':2.5,'legend.frameon':False,'legend.fontsize':11,'pdf.fonttype':42,
    'mathtext.fontset':'stix','axes.titleweight':'bold','axes.titlecolor':I})
def read(key):
    return np.genfromtxt('results/'+key+'.csv',names=True,delimiter=',',encoding='utf8',dtype=None)
def data(key):
    return np.load('results/'+key+'.npz')
def frame(x,y):
    fig,ax=plt.subplots(figsize=(6.6,4.15),layout='constrained')
    ax.set(xlabel=x,ylabel=y)
    ax.grid(axis='y',color='#DDE5E7',lw=.7)
    ax.set_axisbelow(True)
    return ax
def finish(name):
    plt.savefig(F/(name+'.pdf'))
    plt.savefig(F/(name+'.png'),dpi=190)
    plt.close()
mean=r'Mean release $\bar s$'
a=frame('Density $n$','Net growth $f(n)$')
n=np.linspace(0,2.18,400)
a.axhline(0,color=G,lw=1)
a.plot(n,1.16*n*(n-1)*(2-n),color=T)
a.scatter([0,1,2],[0]*3,color=I,zorder=3)
a.text(.18,-.22,'Decline');a.text(1.28,.21,'Growth')
finish('growth')
a=frame(mean,'West minus east, $A$')
a.axhline(0,color=G,label='Homogeneous')
for name,c in [('west',T),('east',O)]:
    d=read('strip_'+name)
    a.plot(d['mean'],d['A'],color=c,label=name.title())
a.scatter([.23729424],[0],color=I,zorder=4)
a.annotate('0.237294',(.23729424,0),(.195,.53),arrowprops={'arrowstyle':'->','color':I})
a.set_xlim(0,.279)
a.legend(loc='lower right')
finish('strip')
a=frame('Position $x$ from the west','Density $n(x)$')
ref=np.genfromtxt('lab1a_1b_reference_profiles.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
for name,c in [('west',T),('east',O),('homogeneous',G)]:
    z=ref[(ref['s_bar']==.195)&(ref['branch']==name)]
    a.plot(z['x'],z['n'],color=c,label=name.title())
a.set_xticks([0,np.pi/2,np.pi],['0',r'$\pi/2$',r'$\pi$'])
a.legend(loc='upper center',ncol=3,bbox_to_anchor=(.5,1.16))
finish('profiles')
a=frame(mean,'West minus east, $A$')
a.axhline(0,color=G,lw=1.6)
for name in ['east','west']:
    d=read('uniform_'+name)
    a.plot(d['s_bar'],d['A'],color=G,lw=1.6)
for tag,c in [('plus',T),('minus',O)]:
    for kind,ls in [('connected','-'),('detached','--')]:
        d=read('diagram_'+tag+'_'+kind)
        a.plot(d['s_bar'],d['A'],ls,color=c)
d=read('folds')
a.scatter(d['s_bar'],d['A'],marker='x',s=65,c=I,zorder=5)
a.set_xlim(.17,.279)
a.legend([Line2D([],[],color=c) for c in [G,T,O]],['Uniform','+0.003','−0.003'],loc='upper right')
finish('bias')
for key,ylabel,labels,cut in [('route','West minus east, $A$',['route_plus','route_minus'],[40,80]),
                              ('select',r'Western coefficient $X_1(0)$',['north2','south2'],[20,150])]:
    a=frame('Continuation step',ylabel)
    for name,c,sign in zip(labels,[T,O],['+','−']):
        d=read(name)
        a.plot(d['A' if key=='route' else 'X1'],color=c,label=sign+('0.003' if key=='route' else '0.005'))
    for i in cut:a.axvline(i,color=G,ls=':',lw=1.4)
    a.legend(ncol=2,loc='center right')
    finish(key)
def pitch(a,D,grey=False):
    for k,c in zip(['strip','north','south'],[G,T,O]):
        v=D[k]
        a.plot(v[:,-1],v[:,1],color=G if grey else c,lw=1.4 if grey else 2.6,label=k.title())
    a.set_xlim(.093,.158)
    a.scatter(D['bp'][-1],0,c=I,zorder=5)
q=r'Western coefficient $X_1(0)$'
for key in ['branches','control']:
    a=frame(mean,q)
    D=data(key)
    pitch(a,D)
    a.annotate(f"{D['bp'][-1]:.6f}",(D['bp'][-1],0),(.132,.085),arrowprops={'arrowstyle':'->','color':I})
    a.legend(loc='lower right')
    finish(key)
a=frame(mean,q)
pitch(a,data('branches'),True)
for key,c in [('plus',T),('minus',O)]:
    D=data(key)
    for k,ls in [('connected','-'),('detached','--')]:
        v=D[k]
        a.plot(v[:,-1],v[:,1],ls,color=c)
    a.scatter(D['fold'][-1],D['fold'][1],marker='x',c=I,s=70,zorder=5)
a.legend([Line2D([],[],color=c) for c in [G,T,O]],['Uniform','+0.0005','−0.0005'],loc='upper right')
finish('fold')
a=frame(r'Latitude $y/L_y$','Redistribution / amplitude')
u=np.linspace(0,1,201)
a.plot(u,np.cos(np.pi*u),c=T,label='Odd')
a.plot(u,np.cos(2*np.pi*u),c=O,label='Even')
a.set_xticks([0,.5,1],['South','Midline','North'])
a.legend(loc='lower left')
finish('shapes')
D=data('maps')
x,y=D['x'],D['y']
fig,axs=plt.subplots(1,3,figsize=(12,4.25),layout='constrained')
cmap=LinearSegmentedColormap.from_list('density',['#253655','#30748A','#73B2AC','#E6D58F','#BC4924'])
for ax,k,t in zip(axs,['strip','north','south'],['Strip','North extends farther','South extends farther']):
    n=D[k+'4'].T
    im=ax.imshow(n,origin='lower',extent=(0,np.pi,0,y[-1]),vmin=.45,vmax=1.41,cmap=cmap)
    ax.contour(x,y,n,[1],colors='white',linewidths=2.5)
    ax.set_xticks([0,np.pi/2,np.pi],['West',r'$\pi/2$','East'])
    ax.set_yticks([0,y[-1]],['South','North'] if k=='strip' else ['',''])
    ax.set_title(t,pad=11,fontsize=14)
fig.colorbar(im,ax=axs,label='Density $n$',shrink=.86)
finish('maps')
a=frame('Highest cosine index $M$','Maximum interior PDE residual')
a.semilogy([2,3,4],[D['check_north'+str(i)][2] for i in [2,3,4]],'o-',c=T,ms=8)
a.set_xticks([2,3,4])
finish('error')
