"""Exhibits for the oral defence. Draw only model quantities and computed states."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
F=Path('talk')
F.mkdir(exist_ok=True)
navy='#152B3C'
blue='#1455AF'
red='#BE4627'
gray='#6B7880'
faint='#CFD6DC'
mpl.rcParams.update({'pdf.fonttype':42,'font.size':14,'legend.frameon':False,'legend.fontsize':12,
    'axes.spines.top':False,'axes.spines.right':False,'text.color':navy,'axes.labelcolor':navy,
    'xtick.color':navy,'ytick.color':navy,'axes.edgecolor':gray,'mathtext.fontset':'stix',
    'lines.linewidth':2.9,'axes.titleweight':'bold','axes.titlepad':12})
def get(k):
    return np.load('results/'+k+'.npz')
def read(k):
    return np.genfromtxt('results/'+k+'.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
def save(k):
    plt.savefig(F/(k+'.pdf'))
    plt.savefig(F/(k+'.png'),dpi=170)
    plt.close()
def start(x,y,size=(7,4.4)):
    fig,a=plt.subplots(figsize=size,layout='constrained')
    a.set(xlabel=x,ylabel=y)
    a.set_axisbelow(True)
    a.grid(axis='y',lw=.7,c='#E3E8EB')
    return a
def tag(a,x,y,s,c=navy,**kw):
    a.text(x,y,s,color=c,fontsize=13,fontweight='bold',**kw)
def point(a,x,y,c):
    a.scatter(x,y,s=54,c=c,edgecolor='white',linewidth=1.2,zorder=8)
m=get('maps')
x,y=m['x'],m['y']
cm=LinearSegmentedColormap.from_list('reserve',['#172D55','#2768A0','#83B8CF','#ECD9B1','#D77B48','#983622'])
def field(a,n,x,y,aspect='equal'):
    h=a.imshow(n.T,extent=[0,x[-1],0,y[-1]],origin='lower',aspect=aspect,cmap=cm,vmin=.45,vmax=1.41)
    a.contour(x,y,n.T,levels=[1],colors='white',linewidths=2.7)
    return h
# Clean field for the opening question.
fig,ax=plt.subplots(figsize=(5,5.4))
fig.subplots_adjust(0,0,1,1)
field(ax,m['north4'],x,y,'auto')
ax.contour(x,y,m['north4'].T,levels=[.5,.6,.7,.8,.9,1.1,1.2,1.3,1.4],colors='white',linewidths=.65,alpha=.65)
ax.axis('off')
save('cover')
fig,axs=plt.subplots(1,3,figsize=(12.6,4.1),layout='constrained')
for a,key,t in zip(axs,['strip','north','south'],['Strip','Northern branch','Southern branch']):
    h=field(a,m[key+'4'],x,y)
    a.set_xticks([0,np.pi],['West','East'])
    a.set_yticks([0,y[-1]],['South','North'] if key=='strip' else ['',''])
    a.set_title(t,fontsize=15)
fig.colorbar(h,ax=axs,shrink=.87,label='Density')
save('maps')
a=start('Density $n$','Net growth $f(n)$')
n=np.linspace(0,2.17,501)
z=1.16*n*(n-1)*(2-n)
a.axhline(0,lw=1,c=gray)
for c,test in [(red,z<=0),(blue,z>=0)]:
    a.fill_between(n,0,z,where=test,color=c,alpha=.10)
    a.plot(n,np.where(test,z,np.nan),color=c)
point(a,[0,1,2],[0]*3,navy)
tag(a,.21,-.22,'Decline',red)
tag(a,1.32,.2,'Growth',blue)
a.set_xticks([0,.5,1,1.5,2])
save('growth')
ref=np.genfromtxt('lab1a_1b_reference_profiles.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
def profile(k,s=.195):
    return ref[(ref['branch']==k)&(ref['s_bar']==s)]
mean=r'Mean release $\bar{s}$'
A=r'West minus east, $A$'
B=r'First coefficient $X_1(0)$'
for detail in [False,True]:
    a=start(mean,A,(8.9,4.1))
    a.axhline(0,lw=2,c=gray)
    for name,c in [('west',blue),('east',red)]:
        d=read('strip_'+name)
        a.plot(d['mean'],d['A'],color=c)
        if detail:point(a,.195,d['A'][np.argmin(abs(d['mean']-.195))],c)
    a.set_xlim(0,.279)
    a.set_ylim(-.98,.98)
    tag(a,.025,.55,'West',blue)
    tag(a,.025,-.64,'East',red)
    tag(a,.013,.055,'Uniform',gray)
    point(a,.237294,0,navy)
    a.annotate('0.237294',(.237294,.02),(.215,.63),arrowprops=dict(arrowstyle='->',color=navy))
    if detail:
        a.axvline(.195,ls=':',lw=1.6,c=navy)
        tag(a,.195,-.89,'0.195',ha='center')
        point(a,.195,0,gray)
    save('slice' if detail else 'strip')
a=start('West to east, $x$','Density $n(x)$')
for k,c,lab in [('homogeneous',gray,'Uniform'),('west',blue,'West'),('east',red,'East')]:
    d=profile(k)
    a.plot(d['x'],d['n'],c=c,label=lab)
a.set_xticks([0,np.pi/2,np.pi],['0',r'$\pi/2$',r'$\pi$'])
a.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,.99))
save('profiles')
a=start('West to east, $x$','Local release at the start of the bias')
a.axhline(.251,c=gray,ls=':',lw=1.5)
for sign,c in [(1,blue),(-1,red)]:
    a.plot(x,.251+sign*.003*np.cos(x),c=c,label=f'{sign*.003:+.3f}')
a.set_xticks([0,np.pi/2,np.pi],['West',r'$\pi/2$','East'])
a.set_yticks([.248,.251,.254])
a.legend(ncol=2,loc='upper center')
save('source')
for key in ['route','selection']:
    a=start('Continuation step',A if key=='route' else B,(8.9,4.12))
    one=key=='route'
    stages=[0,40,80,120] if one else [0,20,150,170]
    limit=.63 if one else .39
    a.set(xlim=(0,stages[-1]),ylim=(-limit,limit))
    for j in stages[1:3]:a.axvline(j,c=gray,lw=1,ls=':')
    a.set_xticks(stages)
    for j,t in enumerate(['Apply','Lower the mean','Remove']):
        tag(a,(stages[j]+stages[j+1])/2,limit*.81,t,ha='center',va='center')
    for idx,key2 in enumerate(['route_plus','route_minus'] if one else ['north2','south2']):
        v=read(key2)['A' if one else 'X1']
        c=[blue,red][idx]
        a.plot(v,color=c)
        point(a,stages[1:],v[stages[1:]],c)
        tag(a,stages[-1]*.41,v[int(stages[-1]*.41)]+np.sign(v[-1])*limit*.13,
            ['+0.003','−0.003'][idx] if one else ['+0.005','−0.005'][idx],c,va='center')
    save(key)
d=profile('west',.158)
fig,(a,b)=plt.subplots(1,2,figsize=(11,3.75),layout='constrained',gridspec_kw={'width_ratios':[1.25,1]})
a.plot(d['x'],d['n'],c=blue)
a.set(xlabel='West to east, $x$',ylabel='Density')
a.set_xticks([0,np.pi],['West','East'])
a.axhline(1,lw=1,ls=':',c=gray)
a.set_yticks([.555,1,1.139],[r'$0.555$',r'$1$',r'$1.139$'])
h=field(b,np.tile(d['n'][:,None],(1,len(y))),d['x'],y)
b.set_xticks([0,np.pi],['West','East'])
b.set_yticks([0,y[-1]],['South','North'])
fig.colorbar(h,ax=b,shrink=.85,label='Density')
save('lift')
a=start(r'Latitude $y/L_y$','Cosine mode')
for j,c in enumerate([gray,blue,red]):
    a.plot(y/y[-1],np.cos(j*np.pi*y/y[-1]),c=c,label=f'j = {j}')
a.set_xticks([0,.5,1],['South','Midline','North'])
a.legend(loc='lower center',bbox_to_anchor=(.5,.98),ncol=3)
save('modes')
for name in ['branches','control','bias','fold']:
    a=start(mean,A if name=='bias' else B)
    if name in ['branches','control']:
        D=get(name)
        for k,c in zip(['strip','north','south'],[gray,blue,red]):
            v=D[k]
            a.plot(v[:,-1],v[:,1],c=c)
        a.set_xlim(.093,.158)
        tag(a,.097,.125,'South',red)
        tag(a,.097,-.136,'North',blue)
        tag(a,.14,.012,'Strip',gray)
        sc=D['bp'][-1]
        point(a,sc,0,navy)
        a.annotate(f'{sc:.6f}',(sc,.004),(.131,.123),arrowprops=dict(arrowstyle='->'))
    else:
        if name=='bias':
            a.axhline(0,c=gray,lw=1.4)
            for k in ['west','east']:
                v=read('uniform_'+k)
                a.plot(v['s_bar'],v['A'],c=gray,lw=1.5)
            a.set_xlim(.17,.279)
        else:
            for k in ['strip','north','south']:
                v=get('branches')[k]
                a.plot(v[:,-1],v[:,1],c=gray,lw=1.5)
            a.set_xlim(.093,.158)
        for i,(key,c) in enumerate([('plus',blue),('minus',red)]):
            for part,style in [('connected','-'),('detached','--')]:
                if name=='bias':
                    d=read('diagram_'+key+'_'+part)
                    u,v=d['s_bar'],d['A']
                else:
                    d=get(key)[part]
                    u,v=d[:,-1],d[:,1]
                a.plot(u,v,style,c=c)
            if name=='bias':
                d=read('folds')[i]
                pt=d['s_bar'],d['A']
            else:
                d=get(key)['fold']
                pt=d[-1],d[1]
            a.scatter(*pt,c=navy,s=80,marker='x',zorder=7,linewidths=2.5)
        unit='0.003' if name=='bias' else '0.0005'
        a.legend([Line2D([],[],c=c) for c in [gray,blue,red]],['Uniform','+'+unit,'−'+unit],
                 ncol=3,loc='lower center',bbox_to_anchor=(.5,.99))
    save(name)
a=start('Highest mode $M$','Maximum interior PDE residual')
z=[m['check_north'+str(i)][2] for i in range(2,5)]
a.semilogy([2,3,4],z,'o-',c=blue,ms=8)
a.set_xticks([2,3,4])
a.set_xlim(1.86,4.25)
a.set_ylim(1e-6,.003)
for i,label in enumerate(['1.21 × 10⁻³','7.92 × 10⁻⁵','3.13 × 10⁻⁶']):
    tag(a,i+2+(0.08 if i!=2 else -.07),z[i]*1.08,label,ha='left' if i!=2 else 'right')
save('accuracy')
a=start('Latitude $y/L_y$','Bias divided by amplitude')
for i,c in [(1,blue),(2,red)]:
    a.plot(y/y[-1],np.cos(i*np.pi*y/y[-1]),color=c,label='Odd' if i==1 else 'Even')
a.axvline(.5,c=gray,lw=1.2,ls=':')
a.set_xticks([0,.5,1],['South','Midline','North'])
a.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,.99))
save('symmetry')
