# the test pictures of docs/QWEN4-PICTURES.md: drawn, into ./pics
import math,random
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import glob
f=[p for p in glob.glob('/usr/share/fonts/truetype/dejavu/*Bold.ttf')]+glob.glob('/usr/share/fonts/truetype/*/*Bold*.ttf')
F=f[0]; print(F)
# small: a word
im=Image.new('RGB',(150,97),(250,248,240)); d=ImageDraw.Draw(im); d.text((12,28),'HARBOR',font=ImageFont.truetype(F,30),fill=(20,30,90)); im.save('pics/small.png')
# wide: shapes
im=Image.new('RGB',(900,210),(255,255,255)); d=ImageDraw.Draw(im)
for x in (110,330,550): d.ellipse((x-70,35,x+70,175),fill=(210,25,30))
d.rectangle((690,40,830,170),fill=(25,60,200)); im.save('pics/wide.png')
# large, photo-like: smooth gradients, waves, noise, text; saved as jpeg
W,H=3017,2011; rng=np.random.default_rng(7)
y,x=np.mgrid[0:H,0:W].astype(np.float32)
a=np.zeros((H,W,3),np.float32)
sky=y<H*0.45
a[...,0]=np.where(sky,90+90*y/(H*0.45),20+25*np.sin(x/37+y/11)); a[...,1]=np.where(sky,140+70*y/(H*0.45),70+30*np.sin(x/53-y/17)); a[...,2]=np.where(sky,215+20*np.cos(x/900),110+40*np.sin(x/29+y/7))
a+=rng.normal(0,6,a.shape)
im=Image.fromarray(a.clip(0,255).astype(np.uint8)); d=ImageDraw.Draw(im)
d.ellipse((2300,150,2650,500),fill=(250,215,60)); d.polygon([(700,1150),(2000,1150),(1800,1420),(860,1420)],fill=(150,30,25)); d.polygon([(1320,330),(1320,1120),(1860,1120)],fill=(245,245,240)); d.rectangle((1290,300,1315,1150),fill=(80,50,30))
d.text((1120,1220),'NAUTILUS',font=ImageFont.truetype(F,130),fill=(255,255,255)); im.save('pics/large.jpg',quality=92)
# behaviour: colours
im=Image.new('RGB',(480,320),(240,240,240)); d=ImageDraw.Draw(im); d.rectangle((40,60,180,260),fill=(20,150,40)); d.polygon([(300,60),(220,260),(420,260)],fill=(240,200,0)); im.save('pics/colours.png')
