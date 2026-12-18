"""Пункты 3 и 5. Построение графиков для task3 и task5."""
from pathlib import Path
import csv
from math import floor, ceil, log10, isclose
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
task3 = folder.parents[1] / 'task3'
tri = folder.parent / 'convergence'
styles = [('UPWIND', '#145DAA', 's', 7), ('MINMOD', '#8042A3', 'o', 9),
          ('VANLEER', '#D53536', '^', 5)]
metrics = [('L1','L_1','Среднее абсолютное отклонение'),
           ('L2','L_2','Среднеквадратичное отклонение'),
           ('ef','e_f','Ошибка положения фронта'),
           ('e_delta',r'e_\Delta','Ширина размазывания фронта')]
data = {}
for dim, filename in [('1D','convergence.csv'),('2D','convergence_2d.csv')]:
    with open((task3 if dim == '1D' else tri) / filename, encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    for scheme, *_ in styles:
        series = [r for r in rows if r['scheme'] == scheme]
        data[dim,scheme] = sorted(series, key=lambda r:int(r['N']))

# Порядок относительно h по каждой паре соседних сеток.
with open(folder / 'orders.csv','w',newline='',encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['dimension','scheme','N1','N2','p_L1','p_L2','p_ef','p_e_delta'])
    for (dim,scheme), series in data.items():
        for a,b in zip(series,series[1:]):
            den = log10(float(a['h'])/float(b['h']))
            w.writerow([dim,scheme,a['N'],b['N']]+[
                round(log10(float(a[k])/float(b[k]))/den,6) for k,*_ in metrics])

def draw(metric, symbol, title, mode, reverse):
    dims = ['1D','2D'] if mode=='comparison' else [mode]
    dest = {'1D': task3, '2D': tri, 'comparison': folder}[mode] / ('descending' if reverse else 'ascending')
    dest.mkdir(exist_ok=True, parents=True)
    values = [log10(float(r[metric])) for (d,s),rows in data.items() if d in dims for r in rows]
    low = floor((min(values)-.095)*2)/2
    high = ceil((max(values)+.095)*2)/2
    # Один и тот же физический размер деления по обеим осям.
    width = 8.0
    height = width*(high-low)/4.5
    fig = plt.figure(figsize=(width+1.35,height+1.65))
    ax = fig.add_axes([.98/(width+1.35),.76/(height+1.65),width/(width+1.35),height/(height+1.65)])
    for scheme,color,marker,size in styles:
        for dim in dims:
            rows = data[dim,scheme]
            x = [log10(int(r['N'])) for r in rows]
            y = [log10(float(r[metric])) for r in rows]
            both = len(dims)==2
            dashed = both and dim=='1D'
            ax.plot(x,y,label=scheme+(' '+dim if both else ''), color=color,
                    linestyle='--' if dashed else '-', linewidth=1.6 if both else 1.8,
                    marker=marker,markersize=size*(.72 if dashed else 1),
                    markeredgewidth=1.5,markerfacecolor='white' if scheme=='MINMOD' or dashed else color)
    ax.set_xticks([i/2 for i in range(2,11)])
    ax.set_yticks([i/2 for i in range(round(2*low),round(2*high)+1)])
    ax.set_xlim((5.15,.85) if reverse else (.85,5.15))
    ax.set_ylim(low-.05,high+.05)
    ax.set_aspect('equal',adjustable='box')
    ax.set_title(title,fontsize=15,pad=12)
    ax.set_xlabel(r'$\log_{10} N$',fontsize=13)
    ax.set_ylabel(r'$\log_{10}('+symbol+r')$',fontsize=13)
    ax.grid(color='#D5DFE8',linewidth=.8)
    ax.set_axisbelow(True)
    if both:
        ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.62/height),frameon=False,fontsize=10)
    else:
        ax.legend(loc='upper left' if reverse else 'upper right', frameon=False,fontsize=10)
    fig.canvas.draw()
    a,b = ax.transData.transform([(1,0),(1.5,.5)])
    assert isclose(abs(b[0]-a[0]),abs(b[1]-a[1]),rel_tol=1e-8)
    fig.savefig(dest / f'convergence_{metric}.png',dpi=250,bbox_inches='tight',pad_inches=.13)
    plt.close(fig)

for reverse in (False,True):
    for mode in ('1D','2D','comparison'):
        for metric,symbol,title in metrics:
            draw(metric,symbol,title,mode,reverse)
