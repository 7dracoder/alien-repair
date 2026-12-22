"""Make vector learning curves, a test-only error map and the asymmetry sweep table."""
import numpy as np
from PIL import Image
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from sweep import ROOT, METHODS, LEVELS, FAMILIES, load

COLORS = ['#274D8B','#00786B','#C54520']


def curves(folder,h):
    c = Canvas(str(folder/'learning.pdf'),pagesize=(480,174))
    c.setFont('Helvetica',9)
    for j,m in enumerate(METHODS):
        c.setFillColor(HexColor(COLORS[j]))
        c.rect(132+82*j,161,12,3,fill=1,stroke=0)
        c.drawString(148+82*j,159,m)
    for metric,title in enumerate(('Training MSE','Validation MSE')):
        left = 34+metric*240
        c.setFillColor(HexColor('#172840'))
        c.setFont('Helvetica-Bold',9)
        c.drawString(left,141,title)
        c.setFont('Helvetica',8)
        avg = h[:,-1,:,:,:,metric].mean((0,1))
        top = np.ceil(avg.max()*100)/100
        for tick in np.linspace(0,top,5):
            y = 27+105*tick/top
            c.setStrokeColor(HexColor('#D7DFE7'))
            c.line(left,y,left+192,y)
            c.drawRightString(left-4,y-3,f'{tick:.3f}')
        for step in [25,100,200,300,400,500]:
            c.drawCentredString(left+192*(step-25)/475,15,str(step))
        c.drawCentredString(left+96,3,'Adam step')
        for j,series in enumerate(avg):
            c.setStrokeColor(HexColor(COLORS[j]))
            c.setLineWidth(1.6)
            c.setDash([4,2] if j==1 else [1,2] if j==2 else [])
            pts = [(left+192*t/19,27+105*v/top) for t,v in enumerate(series)]
            for a,b in zip(pts,pts[1:]):
                c.line(*a,*b)
            c.setDash([])
            c.setLineWidth(0.6)
    c.save()


def save_image(folder,name,rgb):
    im = Image.fromarray(np.rint(rgb*255).astype('uint8'))
    im.resize((im.width*8,im.height*8),Image.Resampling.NEAREST).save(folder/(name+'.png'))


def extension_figures(folder):
    metrics,h = load()
    curves(folder,h)
    db = metrics['test_db']
    with (folder/'extended.tex').open('w') as f:
        for j,k in enumerate(LEVELS):
            scores = db[:,j]
            gain = scores[:,:,1:]-scores[:,:,:1]
            row = [str(k),f'{100*k/128:.3f}'.rstrip('0').rstrip('.')+r'\%']
            row += [f'{v:.2f}' for v in scores.mean((0,1))]
            for col in gain.mean(0).T:
                row.append(f'${col.mean():+.2f}'+r'\pm'+f'{col.std(ddof=1):.2f}$')
            print(' & '.join(row)+r'\\',file=f)
    gallery = []
    for v in range(3):
        line = []
        for family in FAMILIES:
            with np.load(ROOT/f'{family}{v}.npz') as z:
                line.append(z['0target'])
        gallery.append(np.hstack(line))
    save_image(folder,'gallery',np.vstack(gallery))
    # Uniform scale across methods. Gray means outside test, dark means low error.
    with np.load(ROOT/'Moth0.npz') as z:
        save_image(folder,'before',z['0target'])
        save_image(folder,'after',z['16target'])
        test = z['test']
        for name in METHODS:
            err = z['16'+name].ravel()[test]
            t = np.clip(err/.20,0,1)
            colors = np.array([[14,19,46],[217,53,37],[255,234,111]])/255
            rgb = np.full((48*48,3),.74)
            rgb[test] = np.stack([np.interp(t,[0,.5,1],ch) for ch in colors.T],axis=1)
            save_image(folder,name+'Error',rgb.reshape(48,48,3))
