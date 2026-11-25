"""Local, silent scientific animation of the actual Q2 computations.

Use the reference Miniforge interpreter. --preview renders inspection frames.
No network, narration, sound effects, music, or audio stream.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import math
import subprocess
from functools import lru_cache
from pathlib import Path
import imageio_ffmpeg
import matplotlib
matplotlib.use('Agg')
from matplotlib import mathtext, font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.signal import spectrogram, welch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/video'
TEMP=ROOT/'tmp/lfp-animation'
W,H,FPS,DURATION=1600,900,30,120
INK,MUTED,LIGHT,TEAL,RUST,BLUE,BG='#111514','#636c69','#dce3df','#14796e','#b15b39','#4e6584','#fcfdfc'
COLORS=[BLUE,TEAL,RUST]
FONT='/System/Library/Fonts/HelveticaNeue.ttc'
PHASES=[0,17,34,49,68,86,96,108,120]
CAPTIONS=[
 'Select 2 seconds of real 500 Hz LFP, subtract the window mean, and apply a periodic Hann taper.',
 'Project onto sine and cosine components. Squared Fourier magnitude, normalized by sampling rate and taper energy, gives one-sided power density.',
 'Welch averages per-window power density at each frequency. Two-second windows start one second apart.',
 'Integrate 1–100 Hz. Frequency points are 0.5 Hz apart; the two endpoints receive half weight in trapezoidal integration.',
 'Compute PSD and band power separately at three sampled channel depths, then average those three powers within mouse and area.',
 'Three depths were a practical storage and transfer choice. The effect of using all available channels remains untested.',
 'Toy signals: opposing phases cancel when voltage is averaged. Averaging individual channel powers preserves the mean channel power.',
 'Repeat for all areas and 18 mice. Give each mouse equal weight. The supplied voltage reference is retained.'
]

def ease(x):
 x=np.clip(x,0,1)
 return x*x*(3-2*x)
def ramp(t,a,b): return float(ease((t-a)/(b-a)))
def mix(a,b,p): return a+(b-a)*p
def blend(color,alpha=1):
 s=color.lstrip('#');rgb=tuple(int(s[i:i+2],16) for i in (0,2,4))
 return tuple(round(mix(b,c,np.clip(alpha,0,1))) for b,c in zip((252,253,252),rgb))
@lru_cache(maxsize=100)
def font(size=24,bold=False): return ImageFont.truetype(FONT,int(size),index=1 if bold else 0)
def text(draw,x,y,value,size=24,color=INK,anchor='la',alpha=1,bold=False):
 draw.text((round(x),round(y)),value,font=font(size,bold),fill=blend(color,alpha),anchor=anchor)
@lru_cache(maxsize=60)
def formula_image(value,size=27):
 b=io.BytesIO()
 mathtext.math_to_image(value,b,dpi=140,format='png',prop=font_manager.FontProperties(fname=FONT,size=size),color=INK)
 b.seek(0)
 im=Image.open(b).convert('RGBA')
 # Remove the math renderer's white background before compositing.
 rgba=np.asarray(im).copy()
 rgba[:,:,3]=255-np.min(rgba[:,:,:3],axis=2)
 rgba[:,:,:3]=(17,21,20)
 return Image.fromarray(rgba)
def formula(canvas,x,y,value,size=27,alpha=1,max_width=None):
 im=formula_image(value,size)
 scale=min(1,70/im.height,(max_width/im.width) if max_width else 1)
 if scale<1:
  im=im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.LANCZOS)
 if alpha<1:
  im=im.copy();im.putalpha(im.getchannel('A').point(lambda v:round(v*alpha)))
 canvas.paste(im,(round(x),round(y)),im)
def poly(draw,points,color=TEAL,width=2,alpha=1):
 points=[(float(x),float(y)) for x,y in points]
 if len(points)>=2: draw.line(points,fill=blend(color,alpha),width=width,joint='curve')
def circle(draw,x,y,radius=4,color=TEAL,alpha=1,outline=False):
 box=(x-radius,y-radius,x+radius,y+radius)
 if outline: draw.ellipse(box,outline=blend(color,alpha),width=2)
 else: draw.ellipse(box,fill=blend(color,alpha))
def curve(draw,p0,p1,t,color=TEAL,alpha=1,count=4):
 points=[(mix(p0[0],p1[0],u),mix(p0[1],p1[1],ease(u))) for u in np.linspace(0,1,70)]
 poly(draw,points,color,1,alpha*.25)
 for j in range(count):
  u=(t*.19+j/count)%1
  circle(draw,mix(p0[0],p1[0],u),mix(p0[1],p1[1],ease(u)),3,color,alpha)
def axes(draw,box,xlim,ylim,xticks,yticks,xlabel='',ylabel='',alpha=1,
         xfmt=lambda x:f'{x:g}',yfmt=lambda y:f'{y:g}'):
 l,top,r,b=box
 xf=lambda x:l+(np.asarray(x)-xlim[0])/(xlim[1]-xlim[0])*(r-l)
 yf=lambda y:b-(np.asarray(y)-ylim[0])/(ylim[1]-ylim[0])*(b-top)
 poly(draw,[(l,top),(l,b),(r,b)],INK,1,alpha)
 for x in xticks:
  xx=float(xf(x));poly(draw,[(xx,b),(xx,b+5)],INK,1,alpha)
  text(draw,xx,b+13,xfmt(x),18,anchor='ma',alpha=alpha)
 for y in yticks:
  yy=float(yf(y));poly(draw,[(l-5,yy),(l,yy)],INK,1,alpha)
  text(draw,l-12,yy,yfmt(y),18,anchor='rm',alpha=alpha)
 if ylabel: text(draw,l,top-34,ylabel,21,alpha=alpha)
 if xlabel: text(draw,(l+r)/2,b+46,xlabel,21,anchor='ma',alpha=alpha)
 return xf,yf
def trace(draw,box,samples,seconds=2,ymax=1600,color=INK,alpha=1,reveal=1,ticks=True):
 if ticks:
  xf,yf=axes(draw,box,(0,seconds),(-ymax,ymax),np.linspace(0,seconds,3 if seconds==2 else 4),
   [-ymax,0,ymax],'Time (s)','LFP (µV)',alpha,yfmt=lambda y:f'{y:,.0f}')
 else:
  l,top,r,b=box
  xf=lambda x:l+np.asarray(x)/seconds*(r-l)
  yf=lambda y:(top+b)/2-np.asarray(y)/ymax*(b-top)/2
 poly(draw,[(box[0],float(yf(0))),(box[2],float(yf(0)))],LIGHT,1,alpha)
 n=max(2,min(len(samples),int(len(samples)*reveal)))
 xx=xf(np.linspace(0,seconds,len(samples))[:n]);yy=yf(np.clip(samples[:n],-ymax,ymax))
 poly(draw,zip(xx,yy),color,2,alpha)
 return xf,yf
def spectral(draw,box,freq,psd,ymax=31000,alpha=1,color=TEAL,reveal=1,cutoff=None,ticks=True):
 if ticks:
  xf,yf=axes(draw,box,(0,100),(0,ymax),[0,25,50,75,100],[0,10000,20000,30000],
   'Frequency (Hz)','PSD (µV² / Hz)',alpha,yfmt=lambda v:'0' if v==0 else f'{v/1000:.0f}k')
 else:
  l,top,r,b=box
  xf=lambda x:l+np.asarray(x)/100*(r-l)
  yf=lambda y:b-np.asarray(y)/ymax*(b-top)
  poly(draw,[(l,b),(r,b)],LIGHT,1,alpha)
 n=max(2,min(len(freq),int(len(freq)*reveal)))
 xx,yy=xf(freq[:n]),yf(np.minimum(psd[:n],ymax))
 if cutoff is not None:
  mask=freq[:n]<=cutoff;points=list(zip(xx[mask],yy[mask]))
  if len(points)>=2: draw.polygon([(points[0][0],box[3]),*points,(points[-1][0],box[3])],fill=blend(color,alpha*.16))
 poly(draw,zip(xx,yy),color,2,alpha)
 return xf,yf

def load_data():
 with np.load(ROOT/'source/derived_inputs/m01_lfp.npz') as z:
  selected=np.stack([z[f'a3c{i}'] for i in range(3)])
 f,psd=welch(selected,fs=500,window='hann',nperseg=1000,noverlap=500,axis=1,detrend='constant',scaling='density')
 band=(f>=1)&(f<=100);freq=f[band];psd=psd[:,band].astype(float)*1e12
 powers=trapezoid(psd,freq,axis=1)
 reference=json.loads((ROOT/'results/m01.json').read_text())
 np.testing.assert_allclose(powers,np.asarray(reference['diagnostics']['depth_power'][2])*1e12,rtol=5e-6)
 ff,tt,windows=spectrogram(selected[1],fs=500,window='hann',nperseg=1000,noverlap=500,
   detrend='constant',scaling='density',mode='psd')
 windows=windows[band].astype(float)*1e12
 averages=np.cumsum(windows,axis=1)/np.arange(1,windows.shape[1]+1)
 np.testing.assert_allclose(averages[:,-1],psd[1],rtol=8e-6)
 example=selected[1,:3000].astype(float)*1e6;hann=np.hanning(1001)[:-1]
 fft=np.fft.rfft((example[:1000]-example[:1000].mean())*hann)
 direct=(2*np.abs(fft)**2/(500*np.sum(hann**2)))[band]
 np.testing.assert_allclose(direct,windows[:,0],rtol=2e-5,atol=2e-4)
 cohort=np.array([json.loads((ROOT/'results'/f'm{m:02d}.json').read_text())['q']['2'] for m in range(1,19)])*1e12
 return dict(example=example,freq=freq,psd=psd,one=windows[:,0],windows=windows,averages=averages,
   K=averages.shape[1],hann=hann,powers=powers,integral=cumulative_trapezoid(psd[1],freq,initial=0),
   cohort=cohort,means=cohort.mean(axis=0),channel_examples=selected[:,:1000].astype(float)*1e6)

def infrastructure(draw,t):
 text(draw,67,32,'CON²PHYS',20,bold=True)
 text(draw,218,32,'voltage / spectral power',20,MUTED)
 text(draw,W-67,32,'Mouse 1 · Area 3 · 500 Hz',20,MUTED,anchor='ra')
 labels=['LFP','FOURIER','TIME AVERAGE','FREQUENCY INTEGRAL','CHANNELS','MICE']
 stops=[0,17,34,49,68,108];xs=[82,325,568,840,1160,1515]
 poly(draw,[(xs[0],842),(xs[-1],842)],LIGHT,2)
 pos=np.interp(t,stops+[120],xs+[1515]);poly(draw,[(xs[0],842),(pos,842)],TEAL,2)
 for x,label,stop in zip(xs,labels,stops):
  circle(draw,x,842,4,TEAL if t>=stop else LIGHT)
  anchor='la' if x==xs[0] else 'ra' if x==xs[-1] else 'ma'
  text(draw,x,863,label,15,TEAL if t>=stop else MUTED,anchor)
 circle(draw,pos,842,7,TEAL)

def voltage_to_spectrum(canvas,draw,t,d,alpha=1):
 left=(116,235,713,610);right=(900,235,1505,610);f=d['freq']
 raw=d['example'][:1000];tapered=(raw-raw.mean())*d['hann']
 duration=mix(6,2,ramp(t,5,9))
 indices=np.linspace(0,duration*500-1,1800).astype(int);samples=d['example'][indices]
 if t<9:
  l,top,r,b=left;start=0
  draw.rectangle((l,top,min(r,l+2/duration*(r-l)),b),fill=blend(TEAL,alpha*.08))
 if t>=9: samples=mix(raw,tapered,ramp(t,10,15))
 contract=ramp(t,17,20)*(1-ramp(t,32,35))
 left=(left[0],left[1],left[2],mix(610,430,contract))
 if t<34:
  trace(draw,left,samples,duration if t<9 else 2,color=TEAL,alpha=alpha,reveal=ramp(t,0,3))
  if 9<t<17:
   xf=lambda x:left[0]+x/2*(left[2]-left[0]);mid=(left[1]+left[3])/2;scale=(left[3]-left[1])*.39
   for sign in [-1,1]: poly(draw,zip(xf(np.arange(1000)/500),mid+sign*d['hann']*scale),MUTED,1,alpha*.6)
 if t<17:
  text(draw,116,125,'A two-second window lifts out of the recording.',27,alpha=alpha)
  text(draw,116,171,'1,000 samples · adjacent windows share 50%',21,MUTED,alpha=alpha)
  if t>9:
   formula(canvas,128,722,r'$\widetilde{x}[n]=w[n]\,(x[n]-\overline{x})$',27,alpha*ramp(t,9,11))
   text(draw,900,746,'Periodic Hann taper',23,MUTED,alpha=alpha*ramp(t,9,11))
  if t>13: spectral(draw,right,f,np.zeros_like(f),alpha=alpha*ramp(t,13,17)*.4)
  text(draw,116,683,'Recorded voltage',20,MUTED,alpha=alpha)
 elif t<34:
  progress=ramp(t,18,31);selected=max(0,min(198,int(progress*198)));frequency=f[selected]
  text(draw,116,125,'Resolve the window into frequencies.',27,alpha=alpha)
  text(draw,116,171,f'Projection frequency  {frequency:.1f} Hz',22,TEAL,alpha=alpha)
  text(draw,900,171,'1–100 Hz shown · Nyquist limit: 250 Hz',19,MUTED,alpha=alpha)
  xx=np.linspace(116,713,1000);times=np.arange(1000)/500
  for offset,fun,label,color in [(542,np.cos,'cos',TEAL),(610,np.sin,'sin',BLUE)]:
   poly(draw,[(116,offset),(713,offset)],LIGHT,1,alpha*contract)
   poly(draw,zip(xx,offset-24*fun(2*np.pi*frequency*times)),color,2,alpha*contract)
   text(draw,80,offset,label,18,color,'rm',alpha*contract)
  xf,yf=spectral(draw,right,f,d['one'],alpha=alpha,reveal=max(.01,progress))
  if selected>0:
   x,y=float(xf(frequency)),float(yf(d['one'][selected]));poly(draw,[(x,610),(x,y)],TEAL,1,alpha*.6)
   circle(draw,x,y,6,TEAL,alpha);text(draw,x,686,f'{frequency:.1f} Hz',20,TEAL,'ma',alpha)
  curve(draw,(745,360),(866,360),t,TEAL,alpha)
  formula(canvas,115,723,r'$X_j[k]=\sum_{n=0}^{N-1}\widetilde{x}_j[n]e^{-i2\pi kn/N}$',23,alpha,660)
  formula(canvas,900,706,r'$S_j(f_k)=\frac{2|X_j[k]|^2}{f_s\sum_n w[n]^2}$',26,alpha,610)
  text(draw,900,793,'One-sided density · interior frequency bins',17,MUTED,alpha=alpha)
 else:
  progress=ramp(t,34,46);kfloat=1+(d['K']-1)*progress**2.3
  k0=min(d['K']-1,max(0,int(kfloat)-1));k1=min(d['K']-1,k0+1);part=kfloat-math.floor(kfloat)
  average=mix(d['averages'][:,k0],d['averages'][:,k1],part);current=d['windows'][:,k0]
  text(draw,116,125,'Average repeated windows at each frequency.',27,alpha=alpha)
  text(draw,116,171,f'{min(d["K"],int(kfloat)):,} / {d["K"]:,} windows',23,TEAL,alpha=alpha)
  left=(116,235,713,610);start=(t-34)*.85%4;l,top,r,b=left
  draw.rectangle((l+start/6*(r-l),top,l+(start+2)/6*(r-l),b),fill=blend(TEAL,alpha*.08))
  trace(draw,left,d['example'],6,alpha=alpha)
  text(draw,116,683,'Window overlap shown on the 0–6 s excerpt',19,MUTED,alpha=alpha)
  spectral(draw,right,f,np.minimum(current,31000),alpha=alpha*.20,color=MUTED)
  spectral(draw,right,f,average,alpha=alpha)
  curve(draw,(745,420),(866,420),t,TEAL,alpha)
  formula(canvas,115,744,r'$\overline{S}(f_k)=\frac{1}{K}\sum_{j=1}^{K}S_j(f_k)$',29,alpha)
  text(draw,900,741,'Gray: current window',20,MUTED,alpha=alpha)
  text(draw,900,773,'Teal: running average over the recording',20,TEAL,alpha=alpha)

def frequency_integral(canvas,draw,t,d,alpha=1):
 grow=ramp(t,49,52);box=(mix(900,160,grow),235,1505,610)
 if grow<1: trace(draw,(116,235,713,610),d['example'],6,alpha=alpha*(1-grow))
 p=ramp(t,52,64);cursor=1+99*p;f,s=d['freq'],d['psd'][1]
 xf,yf=spectral(draw,box,f,s,alpha=alpha,cutoff=cursor)
 text(draw,160,125,'Accumulate the area under the power density.',27,alpha=alpha)
 text(draw,160,171,'1–100 Hz · every 0.5 Hz point contributes',22,MUTED,alpha=alpha)
 idx=min(197,max(0,np.searchsorted(f,cursor,side='right')-1));dx=cursor-f[idx];sy=np.interp(cursor,f,s)
 power=d['integral'][idx]+dx*(s[idx]+sy)/2
 if p>=1: power=d['powers'][1]
 px,py=float(xf(cursor)),float(yf(sy));poly(draw,[(px,235),(px,610)],TEAL,1,alpha*.55)
 circle(draw,px,py,5,TEAL,alpha)
 text(draw,1480,145,f'{power:,.0f} µV²',37,TEAL,'ra',alpha)
 za=alpha*ramp(t,53,55);zoom=(760,290,1430,438)
 draw.rectangle((zoom[0]-19,zoom[1]-29,zoom[2]+15,zoom[3]+69),fill=blend(BG,za))
 zf=np.arange(49,55.01,.5);zs=np.interp(zf,f,s)
 zx=lambda v:zoom[0]+(v-49)/6*(zoom[2]-zoom[0]);zy=lambda v:zoom[3]-v/max(zs.max()*1.15,1)*(zoom[3]-zoom[1])
 text(draw,zoom[0],zoom[1]-29,'Magnified frequency bins',18,MUTED,alpha=za)
 for i in range(len(zf)-1):
  verts=[(zx(zf[i]),zoom[3]),(zx(zf[i]),zy(zs[i])),(zx(zf[i+1]),zy(zs[i+1])),(zx(zf[i+1]),zoom[3])]
  draw.polygon(verts,fill=blend(TEAL,za*(.10 if i%2 else .22)))
  poly(draw,verts[1:3],TEAL,2,za);poly(draw,[verts[0],verts[1]],TEAL,1,za*.5)
 for v in [49,51,53,55]: text(draw,zx(v),zoom[3]+8,f'{v:g}',16,MUTED,'ma',za)
 poly(draw,[(zx(51),zoom[3]+32),(zx(51.5),zoom[3]+32)],TEAL,2,za)
 text(draw,zx(51.25),zoom[3]+38,'0.5 Hz',17,TEAL,'ma',za)
 formula(canvas,160,715,r'$P_{1-100}=\int_1^{100}\overline{S}(f)\,df\;\approx\;\Delta f\sum_k a_k\overline{S}(f_k)$',28,alpha,1060)
 text(draw,160,802,'199 points · Δf = 0.5 Hz · endpoint weights ½',20,MUTED,alpha=alpha)
 text(draw,1425,747,'µV²/Hz × Hz',24,TEAL,'ra',alpha)
 text(draw,1425,783,'= µV²',24,TEAL,'ra',alpha)

def spatial(canvas,draw,t,d,alpha=1):
 transition=ramp(t,68,71)
 if transition<1:
  full=(160,235,1505,610);new=(530,402,950,493)
  spectral(draw,tuple(mix(a,b,transition) for a,b in zip(full,new)),d['freq'],d['psd'][1],cutoff=100,alpha=alpha,ticks=False)
 text(draw,116,125,'Power is computed separately at each sampled depth.',27,alpha=alpha)
 text(draw,116,171,'Mouse 1 · Area 3 · 47 available channels',22,MUTED,alpha=alpha)
 appear=alpha*transition;probe_x=165;selected=[12,23,34];ys=[300,450,600]
 channel_y=lambda i:266+i/46*372
 poly(draw,[(probe_x,254),(probe_x,653)],MUTED,2,appear)
 for i in range(47):
  yy=channel_y(i);poly(draw,[(probe_x-9,yy),(probe_x+9,yy)],MUTED,1,appear*.4)
  if i in selected: circle(draw,probe_x,yy,6,COLORS[selected.index(i)],appear)
 text(draw,117,676,'Channel rank',18,MUTED,alpha=appear)
 for c,yy in enumerate(ys):
  color=COLORS[c];a=appear*ramp(t,69+c*.7,72+c*.7)
  curve(draw,(181,channel_y(selected[c])),(300,yy),t,color,a,2)
  trace(draw,(302,yy-40,465,yy+40),d['channel_examples'][c],color=color,alpha=a,ticks=False)
  curve(draw,(472,yy),(520,yy),t,color,a,1)
  if transition>=1 or c!=1: spectral(draw,(530,yy-48,950,yy+43),d['freq'],d['psd'][c],alpha=a,color=color,ticks=False,cutoff=100)
  text(draw,302,yy-72,f'Rank {selected[c]}',20,color,alpha=a)
  text(draw,1030,yy-16,f'{d["powers"][c]:,.0f}',28,color,alpha=a)
  text(draw,1155,yy-12,'µV²',20,MUTED,alpha=a)
  curve(draw,(1225,yy),(1385,450),t,color,a*ramp(t,74,78),2)
 a=alpha*ramp(t,77,81);circle(draw,1402,450,12,INK,a,outline=True)
 text(draw,1410,486,f'{d["powers"].mean():,.0f}',34,INK,'ma',a)
 text(draw,1410,531,'µV²',23,MUTED,'ma',a);text(draw,1410,391,'Mean',22,INK,'ma',a)
 formula(canvas,302,715,r'$P_{\mathrm{mouse,area}}=\frac{P_{25\%}+P_{50\%}+P_{75\%}}{3}$',29,alpha*ramp(t,72,75),1070)
 text(draw,302,802,'Approximate quarter, middle and three-quarter channel ranks',18,MUTED,alpha=alpha*ramp(t,72,75))

def why_channels(canvas,draw,t,d,alpha=1):
 transition=ramp(t,86,88);selected=[12,23,34]
 text(draw,116,125,'Three depths are a spatial sample.',27,alpha=alpha)
 text(draw,116,171,'Chosen under storage and transfer limits',22,MUTED,alpha=alpha)
 poly(draw,[(165,254),(165,653)],MUTED,2,alpha)
 for i in range(47):
  yy=266+i/46*372;retained=i in selected;color=COLORS[selected.index(i)] if retained else MUTED
  pulse=.25+.4*(.5+.5*math.sin(t*1.5-i*.18))
  circle(draw,165,yy,5 if retained else 2.5,color,alpha*(1 if retained else pulse))
  if not retained:
   xx=np.linspace(180,475,25);yline=np.linspace(yy,450,25)
   for k in range(0,24,4): poly(draw,zip(xx[k:k+2],yline[k:k+2]),MUTED,1,alpha*.12*transition)
 text(draw,116,676,'47 released sites',19,MUTED,alpha=alpha)
 for c,yy in enumerate([300,450,600]):
  color=COLORS[c];y0=266+selected[c]/46*372
  curve(draw,(181,y0),(515,yy),t,color,alpha,3)
  spectral(draw,(530,yy-48,950,yy+43),d['freq'],d['psd'][c],alpha=alpha,color=color,ticks=False,cutoff=100)
  text(draw,1035,yy-15,f'{d["powers"][c]:,.0f} µV²',24,color,alpha=alpha)
 text(draw,535,231,'Retained PSDs',20,MUTED,alpha=alpha)
 text(draw,1035,662,'44 sites unmeasured here',20,MUTED,alpha=alpha)
 text(draw,302,736,'All-channel power averaging would cover the sampled space more fully.',22,alpha=alpha*transition)
 text(draw,302,774,'Its effect on the Q2 ranking has not been computed.',21,MUTED,alpha=alpha*transition)

def cancellation(canvas,draw,t,alpha=1):
 phase=math.pi*ramp(t,97,105)
 text(draw,116,125,'Watch what happens when voltage is averaged first.',27,alpha=alpha)
 text(draw,116,171,'Toy signals · equal amplitude · changing phase difference',22,MUTED,alpha=alpha)
 times=np.linspace(0,1,900);s1=np.sin(2*np.pi*(times*5-t*.20));s2=np.sin(2*np.pi*(times*5-t*.20)+phase)
 for values,mid,label,color in [(s1,300,'Channel 1',BLUE),(s2,450,'Channel 2',RUST),((s1+s2)/2,600,'Mean voltage',INK)]:
  poly(draw,[(292,mid),(900,mid)],LIGHT,1,alpha);poly(draw,zip(292+times*608,mid-values*49),color,3,alpha)
  text(draw,116,mid-15,label,21,color,alpha=alpha)
 center=(1090,330);circle(draw,*center,71,MUTED,alpha*.25,outline=True);theta=-t*.9
 for angle,color in [(theta,BLUE),(theta-phase,RUST)]:
  endpoint=(center[0]+71*math.cos(angle),center[1]+71*math.sin(angle))
  poly(draw,[center,endpoint],color,3,alpha);circle(draw,*endpoint,4,color,alpha)
 text(draw,1235,299,f'Δφ = {phase/math.pi:.2f}π',27,alpha=alpha)
 for yy,value,label,color in [(515,.5,'Mean channel power',TEAL),(626,(1+math.cos(phase))/4,'Power of mean voltage',INK)]:
  text(draw,1010,yy-38,label,21,color,alpha=alpha)
  draw.rectangle((1010,yy,1010+value/.5*375,yy+12),fill=blend(color,alpha))
  text(draw,1450,yy-7,f'{value:.2f}',25,color,'ra',alpha)
 formula(canvas,292,736,r'$\mathrm{mean}_c\,[P(x_c)]\;\ne\;P\!\left(\mathrm{mean}_c\,[x_c]\right)$',29,alpha,1040)
 text(draw,1010,697,'Toy power units: a.u.²',18,MUTED,alpha=alpha)

def cohort(canvas,draw,t,d,alpha=1):
 text(draw,116,125,'One area estimate per mouse. One vote per mouse.',27,alpha=alpha)
 text(draw,116,171,'The same calculation repeats across 18 mice and three areas.',22,MUTED,alpha=alpha)
 l,r=320,1265;xf=lambda v:l+v/110000*(r-l)
 for a,mid in enumerate([320,470,620]):
  color=COLORS[a];text(draw,116,mid-14,f'Area {a+1}',26,color,alpha=alpha)
  poly(draw,[(l,mid),(r,mid)],LIGHT,1,alpha);enter=ramp(t,108+a*.5,112+a*.5)
  for m,value in enumerate(d['cohort'][:,a]):
   jitter=((m*7)%9-4)*7;x=mix(l,xf(value),ease(max(0,min(1,enter*1.3-m*.014))))
   circle(draw,x,mid+jitter,4.5,color,alpha*.55)
  ma=alpha*ramp(t,113,116);x=xf(d['means'][a])
  draw.polygon([(x,mid-12),(x+10,mid),(x,mid+12),(x-10,mid)],fill=blend(INK,ma))
  text(draw,1325,mid-19,f'{d["means"][a]:,.0f}',31,color,alpha=ma)
  text(draw,1450,mid-10,'µV²',20,MUTED,alpha=ma)
  if t>113:
   for m in range(0,18,4):
    u=(t*.23+m/18)%1;origin=(xf(d['cohort'][m,a]),mid+((m*7)%9-4)*7)
    circle(draw,mix(origin[0],x,ease(u)),mix(origin[1],mid,ease(u)),2,color,alpha*.5)
 text(draw,l,689,'0',18,MUTED,alpha=alpha);text(draw,r,689,'110,000 µV²',18,MUTED,'ra',alpha)
 text(draw,320,738,'Dots: mice     Diamonds: equal-mouse means',22,alpha=alpha)
 text(draw,320,780,'1–100 Hz · three sampled depths per area · supplied reference',21,MUTED,alpha=alpha)

def render(t,d):
 im=Image.new('RGB',(W,H),BG);draw=ImageDraw.Draw(im);infrastructure(draw,t)
 if t<49: voltage_to_spectrum(im,draw,t,d)
 elif t<68: frequency_integral(im,draw,t,d)
 elif t<86: spatial(im,draw,t,d)
 elif t<96: why_channels(im,draw,t,d)
 elif t<108: cancellation(im,draw,t,ramp(t,96,97))
 else: cohort(im,draw,t,d,ramp(t,108,109))
 return im
def sha256(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(4*1024*1024),b''): h.update(chunk)
 return h.hexdigest()
def vtt_time(t): return f'00:{int(t)//60:02d}:{int(t)%60:02d}.000'
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--preview',action='store_true');args=parser.parse_args()
 OUT.mkdir(parents=True,exist_ok=True);TEMP.mkdir(parents=True,exist_ok=True);d=load_data()
 print(f'Validated actual data: {d["K"]} Welch windows; powers {d["powers"]}',flush=True)
 if args.preview:
  for t in [4,13,24,30,40,47,56,65,73,83,91,103,106,117]: render(t,d).save(TEMP/f'preview-{t:03d}.png')
  print('Previews complete.',flush=True);return
 target=OUT/'lfp_to_psd_con2phys.mp4';partial=OUT/'lfp_to_psd_silent.partial.mp4'
 command=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
  '-s',f'{W}x{H}','-r',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(partial)]
 with (TEMP/'encoder.log').open('wb') as err:
  process=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=err)
  try:
   for frame in range(FPS*DURATION):
    t=frame/FPS;process.stdin.write(render(t,d).tobytes())
    if frame%(FPS*10)==0: print(f'{t:.0f}/{DURATION} seconds rendered',flush=True)
   process.stdin.close();code=process.wait()
   if code: raise RuntimeError((TEMP/'encoder.log').read_text())
  except BaseException:
   process.kill();process.wait();raise
 partial.replace(target);render(61,d).save(OUT/'lfp_to_psd_poster.png')
 vtt=['WEBVTT','']
 for start,end,caption in zip(PHASES[:-1],PHASES[1:],CAPTIONS): vtt += [f'{vtt_time(start)} --> {vtt_time(end)}',caption,'']
 (OUT/'lfp_to_psd_annotations.vtt').write_text('\n'.join(vtt))
 (OUT/'lfp_to_psd_transcript.vtt').unlink(missing_ok=True)
 manifest=dict(title='LFP → spectral power',duration_s=DURATION,fps=FPS,resolution=[W,H],audio=False,
  presentation='Continuous scientific animation with changing signals, Fourier bases, spectra, integrals and moving data particles',
  source='Mouse 1, Area 3; channel ranks 12/23/34 of 47; 0–6 s actual LFP excerpt; 18 mice for cohort',
  toy_example='Only the labeled phase-cancellation demonstration is simulated',
  spectral_method='500 Hz, N=1000, periodic Hann, subtract window mean, 50% overlap, mean one-sided PSD; trapezoidal integration 1–100 Hz',
  frequency_spacing_hz=.5,frequency_points=199,welch_windows=d['K'],channel_powers_uv2=d['powers'].tolist(),
  mouse1_area3_uv2=float(d['powers'].mean()),cohort_means_uv2=d['means'].tolist(),
  channel_sampling='Three depth ranks retained; all-channel sensitivity not performed',
  validation=['Direct FFT normalization matches per-window PSD','Window-averaged PSD matches Welch','Powers match original Q2 diagnostics'],
  source_sha256=sha256(ROOT/'source/derived_inputs/m01_lfp.npz'),script_sha256=sha256(__file__),video_sha256=sha256(target))
 (OUT/'lfp_to_psd_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(f'Complete: {target} — video only; no audio stream.',flush=True)
if __name__=='__main__': main()
