"""Convert the course report's Markdown source to a typeset XeLaTeX manuscript."""
import re
from pathlib import Path
from subprocess import run
doc=r'''\documentclass[UTF8,fontset=fandol,11pt,a4paper]{ctexart}
\usepackage[margin=24mm,top=25mm,bottom=24mm,headheight=15pt]{geometry}
\usepackage{amsmath,booktabs,xcolor,graphicx,fancyhdr,hyperref}
\definecolor{ink}{HTML}{172F40}
\definecolor{sea}{HTML}{006B63}
\definecolor{grayblue}{HTML}{41596D}
\hypersetup{colorlinks,urlcolor=ink,pdftitle={面向 VLA 强化学习的多 GPU 调度优化研究}}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small\color{grayblue}智能优化课程设计\quad / \quad 实验报告}
\fancyhead[R]{\small\color{grayblue}具身智能训练系统}
\fancyfoot[C]{\small\color{ink}\thepage}
\ctexset{section/format=\Large\bfseries\color{ink},subsection/format=\large\bfseries\color{ink},section/beforeskip=8pt,section/afterskip=6pt,subsection/beforeskip=8pt,subsection/afterskip=4pt}
\setlength{\parskip}{3pt}
\setlength{\parindent}{2em}
\renewcommand{\arraystretch}{1.30}
\raggedbottom
\setlength{\emergencystretch}{2em}
\begin{document}
'''
def clean(s):
    s=s.replace('%',r'\%').replace('σ',r'$\sigma$').replace('τ',r'$\tau$').replace('ⁱ',r'$^{i}$').replace('−',r'\ensuremath{-}').replace('×',r'$\times$')
    s=re.sub(r'\*\*(.+?)\*\*',lambda m:r'\textbf{'+m[1]+'}',s)
    s=re.sub(r'\[([^\]]+?)\]\((https[^)]+)\)',lambda m:r'\href{'+m[2]+'}{'+m[1]+'}',s.replace('10.1126/science.220.4598.671','10.1126/science.220.4598.671'))
    return s
def table(s):
    lines=s.splitlines()
    output=r'\begin{center}\small\begin{tabular*}{.97\linewidth}{@{\extracolsep{\fill}}l'+('r'*(lines[0].count('|')-2))+r'@{}}\toprule'+'\n'
    for i,line in enumerate(lines):
        if i==1:
            output+='\\midrule\n'
            continue
        output+=' & '.join(clean(item.strip()) for item in line.strip('|').split('|'))+r'\\'+'\n'
    return output+r'\bottomrule\end{tabular*}\end{center}'
for para in Path('report.md').read_text().strip().split('\n\n'):
    if para.startswith(('### 2.3 ','### 2.4 ','### 6.3 ','### 7.2 ','## 2 ','## 3 ','## 4 ','## 5 ','## 6 ','## 7 ','## 参考文献')):
        doc+=r'\newpage'+'\n'
    if para.startswith('# '):
        s=r'\begin{center}{\LARGE\bfseries\color{ink} '+para[2:]+r'}\\[11pt]{\small 姓名\ \rule{24mm}{.4pt}\qquad 学号\ \rule{28mm}{.4pt}\qquad 班级\ \rule{24mm}{.4pt}}\end{center}'
    elif para.startswith('## '):
        s=r'\section*{'+para[3:]+'}'
    elif para.startswith('### '):
        s=r'\subsection*{'+para[4:]+'}'
    elif para.startswith('**'):
        s=r'{\small\noindent '+clean(para)+r'\par}'
    elif para.startswith('$$'):
        s=r'\begin{equation}'+para[2:-2]+r'\end{equation}'
    elif para.startswith('!['):
        cap,path=para[2:-1].split('](')
        scale='.94' if path.startswith('examples/') else '.93' if path=='build/hw.png' else '.9'
        s=r'\begin{center}\includegraphics[width='+scale+r'\linewidth]{'+(path if path.startswith('examples/') else path.replace('.png','.pdf'))+r'}\\[5pt]{\small '+clean(cap)+r'}\end{center}'
    elif para.startswith('*表'):
        s=r'\begin{center}\small '+clean(para[1:-1])+r'\end{center}\vspace{-13pt}'
    elif para.startswith('|'):
        s=table(para)
    elif para.startswith('['):
        s=r'{\small\hangindent=1.7em\noindent '+clean(para)+r'\par}'
    else:
        s=re.sub(r'\[(\d+)\]',lambda m:r'\textsuperscript{['+m[1]+']}',clean(para))
    doc+=s+'\n\n'
Path('report.tex').write_text(doc+'\\end{document}\n')
for i in range(2):
    with open('build/paper.compile','w') as f:
        run(['xelatex','-halt-on-error','-interaction=nonstopmode','-output-directory=build','report.tex'],stdout=f,check=True)
Path('report.pdf').write_bytes(Path('build/report.pdf').read_bytes())
