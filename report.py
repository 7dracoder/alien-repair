"""Generate the figures and tables, then typeset AlienRepair.tex with Tectonic."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import numpy as np
from PIL import Image
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from analysis import values, stats, adaptive
from figures import extension_figures

conditions = ('00','01','10','11')
names = ('Symmetric, random','Symmetric, paired','Wink, random','Wink, paired')


def plot(folder):
    """Plot paired seed-level gains. Each point averages the three fixed designs."""
    c = Canvas(str(folder/'gains.pdf'),pagesize=(480,122))
    c.setFont('Helvetica',9)
    for tick in range(-1,4):
        x = 208+tick*80
        c.setStrokeColor(HexColor('#637285' if not tick else '#d6dce1'))
        c.line(x,25,x,120)
        c.drawCentredString(x,13,str(tick))
    for i,(cond,name) in enumerate(zip(conditions,names)):
        y = 108-i*23
        c.setFillColor(HexColor('#172840'))
        c.drawString(2,y-3,name)
        gain = (values(cond,'Fold1')-values(cond,'Fourier1')).mean(1)
        c.setStrokeColor(HexColor('#738294'))
        c.line(208+gain.min()*80,y,208+gain.max()*80,y)
        for j,v in enumerate(gain):
            c.setFillColor(HexColor('#007567' if v>0 else '#bc4629'))
            c.circle(208+v*80,y+(j-2)*2.6,2.7,stroke=0,fill=1)
    c.setFillColor(HexColor('#172840'))
    c.drawCentredString(286,1,'Test PSNR difference in dB (folded minus ordinary)')
    c.save()


def tables(folder):
    def write(name,rows):
        with (folder/(name+'.tex')).open('w') as f:
            for row in rows:
                print(' & '.join(row).replace('±',r'$\pm$')+r'\\',file=f)
    write('sweep',[[label]+[stats(values('00',m)) for m in methods] for label,methods in
        [('Ordinary',['Raw','Fourier1','Fourier','Fourier12']),
         ('Folded',['FoldRaw','Fold1','Fold','Fold12'])]])
    scores,selection = [],[]
    for cond,name in zip(conditions,names):
        d = values(cond,'Fold1')-values(cond,'Fourier1')
        scores.append([name]+[f'{values(cond,m).mean():.2f}' for m in
                      ['NN','FoldNN','Fourier1','Fold1']]+[stats(d),f'{(d>0).sum()}/15'])
        choose,score=adaptive(cond)
        selection.append([name,str(choose.sum())+'/15',stats(score)])
    write('scores',scores)
    write('selection',selection)


if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        shutil.copy('AlienRepair.tex',folder)
        with np.load('results/examples.npz') as images:
            for key in images.files:
                pixels = (images[key]*255).round().astype('uint8')
                Image.fromarray(pixels).resize((480,480),Image.Resampling.NEAREST).save(folder/(key+'.png'))
            target = images['Ray10Target']
            different = (target != target[:,::-1]).any(axis=2)
            colors = np.where(different[:,:,None], [255,106,86],[14,19,46])
            Image.fromarray(colors.astype('uint8')).resize(
                (480,480),Image.Resampling.NEAREST).save(folder/'asym.png')
            preview=np.concatenate([images['Bug10'+m] for m in ('Input','Fourier1','Fold1','Target')],axis=1)
            Image.fromarray((preview*255).round().astype('uint8')).resize(
                (960,240),Image.Resampling.NEAREST).save('results/preview.png')
        plot(folder)
        tables(folder)
        extension_figures(folder)
        source = folder/"AlienRepair.tex"
        tex = source.read_text()
        for name in ("sweep","scores","selection","extended"):
            tex = tex.replace(chr(92)+"input{"+name+".tex}",(folder/(name+".tex")).read_text().strip())
        source.write_text(tex)
        subprocess.run(['tectonic','--keep-logs','AlienRepair.tex'],cwd=folder,check=True)
        for line in (folder/'AlienRepair.log').read_text().splitlines():
            if 'Overfull' in line:
                print(line)
        shutil.copy(folder/'AlienRepair.pdf','.')
