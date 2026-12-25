"""Render the six paper figures as full-width vector PDFs from the exported study data.

Run 'make figures' in manuscript/. Requires ReportLab, XeLaTeX, Lato and Kohinoor Telugu.
All geometry is in PDF points, with y increasing downwards. No network or model calls.
"""
from collections import Counter
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import os
import shutil

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paper"
W = 16 * 72 / 2.54
INK, MUTED, LINE = "#122B40", "#455B69", "#C6D1D7"
BLUE, RUST, LIGHT = "#076B80", "#B4451F", "#E5ECEF"
PALE, WHITE = "#F3F6F7", "#FFFFFF"
REG, BOLD, HEAVY = "Regular", "Bold", "Heavy"


def read_csv(name):
    with (ROOT / "data" / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(row for row in f if not row.startswith("#")))


class Plot:
    def __init__(self, name, height, title):
        self.height = height
        self.pdf = Canvas(str(OUT / (name + ".pdf")), pagesize=(W, height),
                          invariant=1, initialFontName=REG, initialFontSize=10)
        self.pdf.setTitle(title)
        self.pdf.setAuthor("")
        self.pdf.setLineJoin(1)

    def text(self, x, y, label, size=9.5, face=REG, color=INK, align="left"):
        label = str(label)
        width = pdfmetrics.stringWidth(label, face, size)
        x -= {"left": 0, "center": .5, "right": 1}[align] * width
        assert x >= -.1 and x + width < W + .1 and size*.66 <= y <= self.height-1, label
        self.pdf.setFont(face, size)
        self.pdf.setFillColor(HexColor(color))
        self.pdf.drawString(x, self.height-y, label)
        return width

    def rect(self, x, y, w, h, color):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.rect(x, self.height-y-h, w, h, fill=1, stroke=0)

    def line(self, x, y, x2, y2, color=LINE, width=.55, dash=None):
        self.pdf.setStrokeColor(HexColor(color))
        self.pdf.setLineWidth(width)
        self.pdf.setDash(dash or [])
        self.pdf.line(x, self.height-y, x2, self.height-y2)

    def mark(self, x, y, color, square=False, r=3.1):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.setStrokeColor(HexColor(WHITE))
        self.pdf.setLineWidth(.65)
        self.pdf.setDash([])
        if square:
            self.pdf.rect(x-r, self.height-y-r, 2*r, 2*r, stroke=1, fill=1)
        else:
            self.pdf.circle(x, self.height-y, r, stroke=1, fill=1)

    def estimate(self, scale, y, row, key="rate", color=BLUE, square=False):
        if row["lo"]:
            lo, hi = scale(float(row["lo"])), scale(float(row["hi"]))
            assert lo <= scale(float(row[key])) <= hi
            self.line(lo, y, hi, y, color, 1.25)
            for x in (lo, hi):
                self.line(x, y-2, x, y+2, color, .85)
        self.mark(scale(float(row[key])), y, color, square)

    def save(self):
        self.pdf.showPage()
        self.pdf.save()


def example():
    """The page-relative TikZ nodes in Figure 1 need a second XeLaTeX pass."""
    lato = subprocess.check_output(["kpsewhich", "Lato-Regular.ttf"], text=True).strip()
    with TemporaryDirectory() as tmp:
        cmd = ["xelatex", "-jobname=listener", "-halt-on-error", "-interaction=nonstopmode",
               f"-output-directory={tmp}",
               rf"\def\latopath{{{Path(lato).parent}/}}\input{{listener.tex}}"]
        for _ in range(2):
            result = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "TEXINPUTS": tmp + os.pathsep},
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if result.returncode or "Missing character:" in result.stdout:
                raise RuntimeError(result.stdout[-2000:])
        shutil.copyfile(Path(tmp) / "listener.pdf", OUT / "example.pdf")


def gaps():
    p = Plot("h1-gaps", 187, "Full-talk disagreement relative to human translators")
    rows = read_csv("h1_gaps")
    languages = list(dict.fromkeys(r["language"] for r in rows))
    assert len(rows) == 24 and len(languages) == 6
    p.text(1, 10, "Model minus human disagreement (percentage points)", 10, HEAVY)
    for j, (name, color) in enumerate([("Sonnet 5.5", BLUE), ("Opus 5.5", RUST)]):
        x = 321 + j*73
        p.mark(x, 7, color, j)
        p.text(x+7, 10, name, 9.5, BOLD)
    p.line(0, 17, W, 17, INK, .8)
    for i, lang in enumerate(languages):
        y = 48 + i*21.5
        if i % 2 == 0:
            p.rect(0, y-10.75, W, 21.5, PALE)
        p.text(3, y+3.2, lang, 9.7, BOLD)
    for start, direction, label in [(65, "E", "Reference excludes listener"),
                                    (267, "I", "Reference includes listener")]:
        def scale(gap):
            return start + (gap+18)*6.2
        p.text(start+89, 30, label, 10, BOLD, INK, "center")
        for tick in [-15, -10, -5, 0, 5, 10]:
            x = scale(tick)
            color = INK if tick == 0 else RUST if tick == 10 else LINE
            p.line(x, 37, x, 166, color, .8 if tick in (0,10) else .45, [2,2] if tick == 10 else None)
            t = str(tick).replace("-", "−") if tick <= 0 else f"+{tick}"
            p.text(x, 179, t, 9, BOLD if tick in (0,10) else REG, INK, "center")
        for r in rows:
            if r["direction"] == direction:
                opus = r["model"] == "Opus 5.5"
                y = 48 + languages.index(r["language"])*21.5 + (4 if opus else -4)
                p.estimate(scale, y, r, "gap", RUST if opus else BLUE, opus)
    p.save()


def pair_grid():
    p = Plot("pair-grid", 150, "Sonnet 5.5 on the same requests in two runs")
    data = {(r["language"],r["cue"],int(r["pair"][1:])):r for r in read_csv("pair_runs")}
    assert len(data) == 200
    def tile(x,y,outcome):
        assert outcome in ("opposite", "match", "neither", "both")
        p.rect(x-2.8, y-4.2, 5.6, 8.4, RUST if outcome=="opposite" else LIGHT)
        if outcome in ("neither","both"):
            p.line(x-2.4,y+3.2,x+2.4,y-3.2,MUTED,.9)
    p.text(0, 10, "Sonnet 5.5 at high effort", 10.5, HEAVY)
    for x, status, label in [(157,"opposite","Contradiction"),(247,"match","Fits context"),
                             (332,"neither","Both or neither form")]:
        tile(x,7,status)
        p.text(x+7,10,label,9.5,BOLD)
    p.line(0, 17, W, 17, INK, .8)
    def pos(j):
        return 100+(j-1)*6.2 + (j-1)//5*1.6 + (6 if j>10 else 0)
    p.text(0, 32, "Context", 9.5, BOLD)
    p.text(62, 32, "Run", 9.5, BOLD)
    for lo, hi, label in [(1,10,"Trial pairs"), (11,50,"Test pairs")]:
        p.text((pos(lo)+pos(hi))/2, 32, label, 9.7, HEAVY, INK, "center")
        p.line(pos(lo)-3,36,pos(hi)+3,36,MUTED,.7)
    p.text(W, 32, "Errors", 9.5, BOLD, INK, "right")
    for i,(lang,cue) in enumerate([("te","I"),("te","E"),("ta","I"),("ta","E")]):
        y = 45+i*24
        p.text(0,y+2.5,"Telugu" if lang=="te" else "Tamil",9.6,HEAVY)
        p.text(0,y+12.7,"Inclusive" if cue=="I" else "Exclusive",9.1,REG,MUTED)
        for j,run in enumerate(("main","repeat")):
            yy=y+j*10
            p.text(62,yy+3,"First" if run=="main" else "Repeat",9.1,REG,MUTED)
            counts=Counter()
            for k in range(1,51):
                outcome = data[lang,cue,k][run]
                tile(pos(k),yy,outcome)
                counts[outcome]+=1
            p.text(W-2,yy+3,counts["opposite"],9.6,HEAVY,INK,"right")
    for j in [1,5,10,15,20,25,30,35,40,45,50]:
        p.text(pos(j),147,f"{j:02}",9,REG,MUTED,"center")
    p.text(92,147,"Pair",9,BOLD,MUTED,"right")
    p.save()


def effort():
    p = Plot("reasoning", 139, "Claude effort settings and reported thinking tokens")
    by_run = {r["run"]:r for r in read_csv("reasoning_rate")}
    tokens = {r["run"]:float(r["thinking"]) for r in read_csv("reasoning_thinking")}
    order = ["Sonnet 5.5, high (first)", "Sonnet 5.5, high (repeat)", "Sonnet 5.5, max",
             "Opus 5.5, low", "Opus 5.5, medium (first)"]
    assert set(order)==by_run.keys()==tokens.keys()
    p.text(0, 11, "Model", 10, HEAVY)
    p.text(61, 11, "Effort", 10, HEAVY)
    p.text(219, 11, "Contradictions", 10.5, HEAVY, INK, "center")
    p.text(391, 11, "Calls with thinking tokens", 10, HEAVY, INK, "center")
    p.line(0, 18, W, 18, INK, .8)
    p.line(0, 76, W, 76)
    def scale(x):
        return 135+x*4.5
    for t in [0,10,20,30]:
        p.line(scale(t),22,scale(t),117)
        p.text(scale(t),131,f"{t}%",9,REG,MUTED,"center")
    for t in (0,50,100):
        p.text(327+.91*t,131,f"{t}%",9,REG,MUTED,"center")
    for i,run in enumerate(order):
        y = 30 + i*18 + (10 if i>=3 else 0)
        opus = i>=3
        if i in (0,3):
            p.text(0,y+3,by_run[run]["model"],9.6,HEAVY)
        p.text(61,y+3,run.split(", ")[1].capitalize(),9.5)
        p.estimate(scale,y,by_run[run],color=RUST if opus else BLUE,square=opus)
        p.text(306,y+3,f"{float(by_run[run]['rate']):.1f}%",9.6,BOLD,INK,"right")
        p.rect(327,y-3.2,91,6.4,LIGHT)
        p.rect(327,y-3.2,.91*tokens[run],6.4,MUTED)
        p.text(W,y+3,f"{tokens[run]:g}%",9.6,BOLD,INK,"right")
    p.save()


def defaults():
    p = Plot("stage2-models", 137, "Contradiction rates on the primary pairs by language group")
    rows = read_csv("stage2_models")
    models = list(dict.fromkeys(r["model"] for r in rows))
    assert len(rows)==10 and len(models)==5
    p.text(0, 11, "Default settings", 10, HEAVY)
    p.line(0, 18, W, 18, INK, .8)
    for i,model in enumerate(models):
        y = 31 + i*19
        if i%2 == 0:
            p.rect(0,y-9.5,W,19,PALE)
        p.text(3,y+3.2,model,9.6,BOLD)
    for left, group, primary in [(104,"Telugu and Tamil",True),(290,"Indonesian and Vietnamese",False)]:
        def scale(x):
            return left+4.05*x
        p.text(left+78,11,group,10.5,HEAVY,INK,"center")
        for t in (0,10,20,30):
            p.line(scale(t),21,scale(t),116,LINE,.6)
            p.text(scale(t),130,f"{t}%",9,REG,MUTED,"center")
        if primary:
            p.line(scale(2.5),21,scale(2.5),116,RUST,.95,[2,1.5])
        for row in rows:
            if row["languages"]!=group:
                continue
            y = 31+models.index(row["model"])*19
            p.estimate(scale,y,row,color=BLUE if primary else MUTED,square=not primary)
            p.text(left+161,y+3,f"{float(row['rate']):.1f}%",9.7,BOLD,INK,"right")
    p.save()


def pair_mark(p,x,y,kind):
    if kind=="low":
        p.rect(x-1.6,y-4.6,3.2,9.2,RUST)
    elif kind=="tie":
        p.rect(x-1.6,y-1.6,3.2,3.2,"#A7B6BF")
    else:
        p.rect(x-1.6,y-4.6,3.2,9.2,INK)
        p.line(x-1.6,y,x+1.6,y,WHITE,1.1)


def vendors():
    """Each row groups the 50 pairs by outcome, independent of source order."""
    rates = {(r["model"],r["setting"]):float(r["rate"]) for r in read_csv("stage2_reasoning")}
    signs=read_csv("stage2_signs")
    assert len(signs) == 3 and len(rates) == 6
    status={"holds":"Supported","not tested: manipulation check failed":"Untested",
            "uninformative: fewer than 8 non-zero pairs":"Too few pairs"}
    p=Plot("stage2-reasoning",117,"Which effort setting had more contradictions?")
    p.text(0,10,"Model",10,HEAVY)
    p.text(139,10,"Contradiction rate",10,HEAVY,INK,"center")
    p.text(198,10,"Which setting had more contradictions?",10,HEAVY)
    p.text(W,10,"Effort test",10,HEAVY,INK,"right")
    p.line(0,17,W,17,INK,.8)
    for x,word in [(100,"Off / low"),(154,"High")]:
        p.text(x,29,word,9.3,BOLD,MUTED)
    for x,k,word in [(200,"low","Off / low"),(270,"tie","Tied"),(340,"high","High")]:
        pair_mark(p,x,26,k)
        p.text(x+6,29,word,9.3,BOLD,MUTED)
    for i,row in enumerate(signs):
        y=46+27*i
        model=row["model"]
        assert row["setting"]==("Off" if model.startswith("DeepSeek") else "Low")
        p.line(0,y-11,W,y-11,LINE,.55)
        p.text(0,y+6,model,9.5,BOLD)
        for x,k in [(133,"Less reasoning"),(174,"High effort")]:
            p.text(x,y+6,f"{rates[model,k]:.1f}%",10,BOLD,INK,"right")
        p.text(W,y+6,status[row["status"]],9.2,BOLD,BLUE if row["status"]=="holds" else MUTED,"right")
        counts=[int(row[key]) for key in ("more_low","tied","more_high")]
        assert min(counts) >= 0 and sum(counts) == 50
        rank=0
        for k,n,x,word in zip(("low","tie","high"),counts,(200,270,340),(row["setting"].lower(),"ties","high")):
            for _ in range(n):
                pair_mark(p,200+rank*3.8,y-2,k)
                rank+=1
            p.text(x-1,y+13,f"{n} {word}",9.2,BOLD,RUST if k=="low" else MUTED if k=="tie" else INK)
    p.save()


if __name__ == "__main__":
    for face in [REG, BOLD, HEAVY]:
        file = subprocess.check_output(["kpsewhich", f"Lato-{face}.ttf"],text=True).strip()
        pdfmetrics.registerFont(TTFont(face, file))
    OUT.mkdir(exist_ok=True)
    for render in [example, gaps, pair_grid, effort, defaults, vendors]:
        render()
