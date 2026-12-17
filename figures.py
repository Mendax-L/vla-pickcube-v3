"""Generate the report's original diagrams with XeLaTeX and Ghostscript."""
import csv
from pathlib import Path
from subprocess import run

out=Path('build')
out.mkdir(exist_ok=True)
def make(name,drawing):
    source=r'''\documentclass[tikz,border=3pt]{standalone}
\usepackage[UTF8,fontset=fandol]{ctex}
\usetikzlibrary{arrows.meta,positioning,calc}
\definecolor{navy}{HTML}{18384F}
\definecolor{green}{HTML}{007765}
\definecolor{rust}{HTML}{AA471F}
\begin{document}
\begin{tikzpicture}[>=Stealth, text=navy, font=\small]
'''+drawing+r'''\end{tikzpicture}
\end{document}'''
    (out/(name+'.tex')).write_text(source)
    with (out/(name+'.logtxt')).open('w') as f:
        run(['xelatex','-halt-on-error','-interaction=nonstopmode','-output-directory=build','build/'+name+'.tex'],stdout=f,check=True)
    run(['gs','-q','-dBATCH','-dNOPAUSE','-sDEVICE=png16m','-dTextAlphaBits=4','-dGraphicsAlphaBits=4','-r300','-o','build/'+name+'.png','build/'+name+'.pdf'],check=True)

make('fig1',r'''
\tikzset{unit/.style={draw=navy!60,fill=navy!4,align=center,rounded corners=2pt,minimum width=2.95cm,minimum height=1.16cm},
link/.style={->,very thick,navy!85},note/.style={fill=white,font=\footnotesize,inner sep=2pt}}
\node[unit] (sim) at (0,0) {\bfseries 仿真与渲染\\[-1pt]\footnotesize 执行动作，生成观测};
\node[unit] (pol) at (0,-2.55) {\bfseries 基础策略与残差\\[-1pt]\footnotesize VLA 推理和动作修正};
\node[unit] (q) at (4.55,0){\bfseries 交付队列\\[-1pt]\footnotesize 至多暂存两批};
\node[unit,draw=green,fill=green!5] (r) at (9.2,0){\bfseries 经验回放池\\[-1pt]\footnotesize CPU 存储与采样};
\node[unit,draw=green,fill=green!5] (l) at (9.2,-2.55){\bfseries SAC 学习器\\[-1pt]\footnotesize 更新残差网络};
\draw[link] (sim)--node[note]{新经验}(q);
\draw[link] (q)--node[note]{入池}(r);
\draw[link] (sim.south)++(-.7,0)--node[note]{观测}($(pol.north)+(-.7,0)$);
\draw[link] (pol.north)++(.7,0)--node[note]{动作}($(sim.south)+(.7,0)$);
\draw[link,green] (r)--node[note]{每批抽取 64 条}(l);
\draw[link,green] (l)--node[note]{每 8 次更新发布残差策略}(pol);
\draw[->,rust,dashed,thick] (q.south)--++(0,-.7) -| node[note,pos=.25,text=rust]{队列满时采集端等待} ($(pol.north east)+(-.14,0)$);
''')
with open('checks/virtual/sensitivity.csv') as f:
    rows=list(csv.DictReader(f))
coords=' '.join(f"({float(r['replay_pct']):.6f},{float(r['saving_pct']):.6f})" for r in rows)
make('fig2',r'''
\begin{scope}[x=.127cm,y=.175cm]
\fill[green!5] (0,0) rectangle (89.213,18);
\fill[rust!6] (89.213,-3) rectangle (100,0);
\foreach \y in {-2,0,5,10,15}{\draw[navy!16] (0,\y)--(100,\y);\node[left] at (0,\y){\y};}
\draw[navy!60] (0,0)--(100,0);
\foreach \x in {0,20,40,60,80,100}{\node[below] at (\x,-3){\x};}
\node[above right] at (-3,18){作业时间缩短比例（\%）};
\node[below] at (50,-5.3){回放采样占单卡学习时间的比例（\%）};
\draw[navy,dashed] (89.213,0)--(89.213,14);
\draw[green,very thick] plot coordinates {'''+coords+r'''};
\fill[green] (3.571,15.907) circle (2pt);
\node[anchor=west,fill=white,inner sep=2pt] at (7,16){更新开销较高：15.91\%};
\fill[green] (83.9286,.9816) circle (2pt);
\draw[navy!65] (83.9286,.9816)--(68,2.2);
\node[anchor=east,fill=white,inner sep=2pt] at (68,2.2){采样开销较高：0.98\%};
\node[anchor=east,fill=white,inner sep=2pt] at (88,13){两种布局耗时相同（89.21\%）};
\end{scope}
''')
