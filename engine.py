import cv2 as cv, numpy as np
from js import inferWeb, progress
async def run_tensor(key,img):
    data=np.ascontiguousarray(img.transpose(2,0,1),dtype=np.float32)
    result=await inferWeb(key,data,img.shape[0],img.shape[1])
    return np.frombuffer(result.to_py(),dtype=np.float32).copy()
async def sample(im,cx,cy,L,flip):
    M=np.float32([[256/L,0,128-256*cx/L],[0,256/L,128-256*cy/L]])
    t=cv.warpAffine(im,M,(256,256),borderValue=(255,255,255))
    if flip:t=t[:,::-1]
    t=(t-[123.675,116.28,103.53])/[58.395,57.12,57.375]
    a,b=(await run_tensor('animal',t)).reshape((2,17,512))[:,:3]
    pts=np.column_stack([a.argmax(1),b.argmax(1)])/2
    if flip:pts[:,0]=255-pts[:,0]
    ind=[*np.argsort(pts[:2,0]),2]
    return ((pts[ind]-128)*L/256+[cx,cy]),np.minimum(a.max(1),b.max(1))[ind]

async def locate(im):
    h,w=im.shape[:2]
    if im.std()<4:return None
    x0,y0,bw,bh=cv.boundingRect((im.min(2)<245).astype('uint8'))
    if max(bw,bh)<.78*max(h,w) and min(bw,bh)>64:
        pad=int(.10*max(bw,bh))
        l,t=max(x0-pad,0),max(y0-pad,0)
        crop=im[t:y0+bh+pad,l:x0+bw+pad]
    else:crop=im;l=t=0
    hh,ww=crop.shape[:2]
    pairs=[await sample(crop,ww/2,hh*cy,L*max(ww,hh),f) for cy,L in [(.5,1.12),(.43,.95),(.4,.83)] for f in (0,1)]
    pts,conf=map(np.array,zip(*pairs))
    ok=conf.min(axis=1)>.48
    if ok.sum()<4:return None
    pts+=np.array([l,t]);p=np.median(pts[ok],axis=0)
    D=np.linalg.norm(p[1]-p[0])
    if not .085*min(h,w)<D<.58*min(h,w):return None
    if (np.linalg.norm(pts[ok]-p,axis=2).max(axis=1)<.12*D).sum()<4:return None
    u=(p[1]-p[0])/D;v=np.array([-u[1],u[0]])
    offset=(p[2]-p[:2].mean(0))/D
    if u[0]<.70 or not .36<offset@v<1.62 or abs(offset@u)>.63:return None
    if np.any(p<0) or np.any(p>=[w,h]):return None
    gray=cv.cvtColor(im,cv.COLOR_RGB2GRAY)
    for x,y in p.astype(int):
        r=max(4,int(.21*D))
        patch=gray[max(0,y-r):y+r,max(0,x-r):x+r]
        if patch.std()<7 or np.percentile(patch,20)>180:return None
    return p


async def infer(im):
    h,w=im.shape[:2]
    factor=min(770/min(h,w),1120/max(h,w))
    shape=tuple(max(14,round(i*factor/14)*14) for i in (w,h))
    x=(cv.resize(im,shape,interpolation=cv.INTER_CUBIC)/255-[.485,.456,.406])/[.229,.224,.225]
    y=(await run_tensor('small',x)).reshape(shape[::-1])
    y=cv.resize(y,(w,h),interpolation=cv.INTER_CUBIC)
    lo,hi=np.percentile(y,[1,99.95])
    return np.clip((y-lo)/max(hi-lo,1e-6),0,1).astype('float32')
async def process():
    im=cv.cvtColor(cv.imread('/photo.png'),cv.COLOR_BGR2RGB)
    h,w=im.shape[:2]
    def write(name,t):
        assert cv.imwrite('/'+name+'.png',np.uint8(np.clip(t,0,1)*255+.5))
    g=cv.cvtColor(im,cv.COLOR_RGB2GRAY).astype('float32')/255
    Y,X=np.indices(g.shape,dtype=np.float32)
    scale=min(w,h)/864
    def B(t,r):return cv.GaussianBlur(t,(0,0),max(.45,r*scale))
    mask=B((im.min(2)<246).astype('float32'),2)
    p=await locate(im)
    preview=im.copy()
    progress(38)
    d=B(await infer(im),3)
    z=np.interp(d,[0,.18,.32,.49,.59,.70,.8,.90,1],[0,.12,.235,.46,.625,.799,.88,.917,.935]).astype('float32')
    if p is not None:
        D=np.linalg.norm(p[1]-p[0])
        u=(p[1]-p[0])/D;v=np.array([-u[1],u[0]])
        p[:2]+=v*.027*D
        p[2]+=v*.033*D
        center=p[:2].mean(0)
        cx,cy=center+.20*D*v
        x0,x1=max(0,round(cx-1.47*D)),min(w,round(cx+1.47*D))
        y0,y1=max(0,round(cy-1.47*D)),min(h,round(cy+1.47*D))
        progress(62)
        f=await infer(im[y0:y1,x0:x1])
        taper=np.sin(np.linspace(0,np.pi,x1-x0))[None,:]*np.sin(np.linspace(0,np.pi,y1-y0))[:,None]
        z[y0:y1,x0:x1]+=.82*(f-B(f,22))*taper
    progress(83)
    def avg(s):return B((.35*g+.65*np.sqrt(g+.02))*mask,s)/(B(mask,s)+1e-5)
    a,b,c,e=[avg(s) for s in [1.05,3.4,9,23]]
    dy,dx=np.gradient(a)
    P,Q,R=B(dx*dx,3),B(dy*dy,3),B(dx*dy,3)
    angle=.5*np.arctan2(2*R,P-Q)
    tx,ty=-np.sin(angle)*scale,np.cos(angle)*scale
    coherence=np.hypot(P-Q,2*R)/(P+Q+.00003)
    def along(t):
        return sum(cv.remap(t,X+i*tx,Y+i*ty,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT) for i in [-3,-1,0,1,3])/5
    tex=.104*np.tanh((along(a-b)*(.14+.30*coherence)+along(b-c)*(.21+.17*coherence)+.21*(c-e))/.104)
    def finish(t):return B(mask,2.6)*np.where(t>.91,.91+.087*np.tanh((t-.91)/.087),t)
    write('base',finish(z+tex))
    if p is not None:
        def coords(pt):
            x=(X-pt[0])/D;y=(Y-pt[1])/D
            return x*u[0]+y*u[1],x*v[0]+y*v[1]
        def S(a,b,r,s):return np.exp(-.5*(((U-a)/r)**2+((V-b)/s)**2))
        yaw=np.clip((p[2]-center)@u/D,-.32,.32)
        U,V=coords(center)
        z+=.055*S(0,-.56,.72,.37)
        for i,pt in enumerate(p):
            U,V=coords(pt)
            rw=(.15*(1+(1-2*i)*yaw*.58) if i<2 else .258)
            rh=.145 if i<2 else .157
            cv.ellipse(preview,tuple(np.rint(pt).astype(int)),(round(rw*D),round(rh*D)),np.degrees(np.arctan2(u[1],u[0])),0,360,(55,255,175),max(1,round(D/90)))
            cv.circle(preview,tuple(np.rint(pt).astype(int)),max(2,round(.013*D)),(255,180,35),-1)
            if i<2:
                radius=np.hypot(U/rw,V/rh)
                z-=.123*S(0,0,.26,.21)
                z+=.133*np.maximum(1-(radius/1.13)**2,0)**1.35-.062*np.exp(-((radius-1)/.16)**2)
                z+=.036*np.exp(-((radius-1.24)/.19)**2)*np.clip(V/rh,0,1)-.046*S(0,0,.055,.055)
                tex*=1-.29*np.exp(-(radius/1.08)**6)
            else:
                radius=np.hypot(U/rw,V/rh*(1+.2*(U/rw)**2))
                z+=-.115*S(0,0,.36,.255)+.137*S(0,-.02,.22,.13)-.089*S(-.19*yaw,.39,.61,.24)
                z+=.035*np.tanh((1-radius)*6)*np.exp(-radius**4/4)
                # Keep the nostril recesses tied to the darkest areas within each nasal wing.
                for side in [-1,1]:
                    region=(abs(U-(.105*side+.24*yaw))<.072)&(abs(V-.047)<.052)
                    if region.any():
                        weights=np.maximum(.001,np.percentile(g[region],65)-g[region])
                        nx,ny=[np.average(t[region],weights=weights) for t in (U,V)]
                        z+=-.088*S(nx,ny,.051,.027)+.023*S(nx,ny+.044,.054,.019)
                tex*=1-.43*S(0,0,.21,.14)
    write('portrait',finish(z+tex))
    write('compact',finish(z+B(tex,2.1)*1.04))
    cv.imwrite('/check.png',cv.cvtColor(preview,cv.COLOR_RGB2BGR))
    return p is not None
