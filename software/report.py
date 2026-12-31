"""Rebuild the eight-page study with the reference experiment results (optional).
Requires ReportLab and Windows fonts. See README.md for the portable experiments.
"""
import sys
from pathlib import Path
import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph
from diagnostics import Results, records

HERE = Path(__file__).resolve().parent
FONTS = Path("C:/Windows/Fonts")
for family, faces in {"Text": ["georgia", "georgiab", "georgiai", "georgiaz"],
                      "Sans": ["calibri", "calibrib", "calibrii", "calibriz"]}.items():
    for suffix, face in zip(("", "B", "I", "BI"), faces):
        fm.registerFont(TTFont(family+suffix, str(FONTS / (face+".ttf"))))
    fm.registerFontFamily(family, normal=family, bold=family+"B",
                          italic=family+"I", boldItalic=family+"BI")

W,H = A4
L = 49
D = W-2*L
R = W-L
blue = "#3559BB"
navy, ink, teal, rust = "#152F47", "#192F41", "#006D66", "#B44920"
gray, line, pale, cool = "#42596A", "#C8D7DF", "#F2F6F8", "#E4F4F0"
title = "How much history should a conformal predictor keep?"


def percent(p, d=2):
    return f"{p*100:.{d}f}%"


def effect(old, new):
    return f"{100*(old-new)/old:.1f}%"


class Page:
    def __init__(self, canvas, index, label):
        self.c = canvas
        self.index = index
        self.y = 57
        self.text(L, 33, "CONFORMAL PREDICTION", "SansB", 11, teal)
        self.text(R, 33, label, "Sans", 11, gray, "r")
        self.rule(42)
        self.rule(H-41)
        self.text(L, H-25, "Learning Systems      /      Final project", "Sans", 11, gray)
        self.text(R, H-25, f"{index}   /   8", "SansB", 11, navy, "r")

    def rule(self, y, x1=L, x2=R, col=line, width=.6):
        self.c.setStrokeColor(HexColor(col))
        self.c.setLineWidth(width)
        self.c.line(x1,H-y,x2,H-y)

    def text(self, x,y,s,face="Sans",size=11,color=ink,align="l"):
        self.c.setFillColor(HexColor(color))
        self.c.setFont(face,size)
        draw = {"l":self.c.drawString,"r":self.c.drawRightString,
                "c":self.c.drawCentredString}[align]
        draw(x,H-y,s)

    def heading(self, s, big=False):
        size=26 if big else 21
        for row in s.split("\n"):
            assert fm.stringWidth(row, "SansB", size) < D, row
            self.text(L, self.y+size, row, "SansB", size, navy)
            self.y+=size+2
        self.y+=10

    def sub(self, s):
        self.y+=4
        self.text(L,self.y+13,s,"SansB",14,teal)
        self.y+=21

    def p(self, s, after=8, face="Text", col=ink, lead=15.25, left=0):
        sty=ParagraphStyle("body",fontName=face,fontSize=11,leading=lead,
                           textColor=HexColor(col),splitLongWords=False)
        obj=Paragraph(s,sty)
        _, height=obj.wrap(D-left,1000)
        obj.drawOn(self.c,L+left,H-self.y-height)
        self.y+=height+after

    def formula(self, s):
        assert fm.stringWidth(s,'SansB',12) < D, s
        self.text(W/2,self.y+13,s,"SansB",12,navy,"c")
        self.y+=23

    def caption(self, s):
        self.p(s,8,"Sans",gray,13.5)

    def table(self,rows,units,*,highlight=(),left=(0,),rowh=22):
        assert len(units)==len(rows[0])
        xs=L+D*np.r_[0,np.cumsum(units)]/sum(units)
        for i,row in enumerate(rows):
            bg = navy if not i else cool if i in highlight else ("#FFFFFF" if i%2 else pale)
            self.c.setFillColor(HexColor(bg))
            self.c.rect(L,H-self.y-rowh,D,rowh,stroke=0,fill=1)
            for j,s in enumerate(row):
                face="SansB" if not i or i in highlight else "Sans"
                col="#FFFFFF" if not i else (teal if i in highlight else ink)
                if fm.stringWidth(s,face,11)>xs[j+1]-xs[j]-10:
                    raise ValueError(f"Table too wide on page {self.index}, {s}")
                self.text(xs[j]+6 if j in left else xs[j+1]-6,self.y+rowh/2+3.6,s,
                          face,11,col,"l" if j in left else "r")
            self.y+=rowh
        self.rule(self.y)
        self.y+=8

    def end(self):
        print("Page", self.index, "space left", round(H-44-self.y,1))
        if self.y>H-44:
            raise ValueError(f"Overflow on page {self.index}")
        self.c.showPage()


def plot(p, x, y, width, height, labels, methods, ticks, y_ticks, domain,
         heading, xlabel, percent_axis=False, target=None):
    """Vector chart. Coordinates are in points measured down from the top."""
    c=p.c
    p.text(x,y+12,heading,"SansB",12,navy)
    a=x+(36 if percent_axis else 22)
    b=x+width-9
    u=y+26
    v=y+height-34
    def xx(val):
        return a+(b-a)*(val-domain[0])/(domain[1]-domain[0])
    def yy(val):
        return v-(v-u)*(val-y_ticks[0])/(y_ticks[-1]-y_ticks[0])
    for val in y_ticks:
        p.rule(yy(val),a,b)
        p.text(a-6,yy(val)+3.5,percent(val,0) if percent_axis else f"{val:g}",
               "Sans",11,gray,"r")
    for tick in ticks:
        p.text(xx(tick),v+14,str(tick),"Sans",11,gray,"c")
    p.text((a+b)/2,v+30,xlabel,"Sans",11,gray,"c")
    c.saveState()
    if target is not None:
        c.setDash([3,2])
        p.rule(yy(target),a,b,gray,1)
        c.setDash([])
    for vals,col in methods:
        assert min(vals)>=y_ticks[0] and max(vals)<=y_ticks[-1], (heading,min(vals),max(vals))
        path=c.beginPath()
        for j,(lag,val) in enumerate(zip(labels,vals)):
            (path.lineTo if j else path.moveTo)(xx(lag),H-yy(val))
        c.setLineWidth(1.85)
        c.setLineJoin(1)
        c.setStrokeColor(HexColor(col))
        c.drawPath(path)
    c.restoreState()


def key(p, items):
    for x,(label,col) in items:
        p.rule(p.y+7,L+x,L+x+19,col,2.3)
        p.text(L+x+24,p.y+10,label,"SansB",11,col)
    p.y+=18


def intro(c, r):
    p=Page(c,1,"Background and problem setup")
    p.heading("How much history should a conformal\npredictor keep?",True)
    p.sub("Abstract")
    cb,wb,sb=r.get("jumps","base")
    cj,wj,sj=r.get("jumps","joint")
    ch=r.get("weak","joint","41-41")[0]
    cg=r.get("weak","guarded","41-41")[0]
    p.p(f"We study when to discard observations in the weighted split method of Barber et al. [1]. Our first rule detects a regression change using training labels alone and restarts both fitting and calibration. On 200 paths with coefficient jumps it reduced mean width by {effect(wb,wj)} at {percent(cj)} coverage. Our second rule keeps just enough old weight to limit the loss of information in any predictor direction. In a stress test where one feature briefly had little variation, this raised coverage at its return from {percent(ch)} to {percent(cg)}, at the cost of wider intervals. It also recovered coverage on electricity transfers. On bicycle rentals, both rules fell short of the 90% target.")
    p.heading("1   Background and problem setup")
    p.p("At time t we observe features x and announce an interval [L, U] before seeing Y. The aim is to cover Y with probability at least 90% while keeping the interval short. For instance, yesterday’s electricity transfers may be a poor guide to today’s transfers after a market change. But using only the last few hours may leave no evidence about how transfers respond to an unusual price.")
    p.sub("From exchangeability to a prediction interval")
    p.p("As in Lecture 1 [2], exchangeability means that the joint distribution is unchanged by permutations. Fit f on a separate training sample. On m calibration pairs, compute the errors |Y − f(X)|. If these pairs and the test pair are exchangeable given training, the test error has a uniform rank among the m + 1 errors after random tie breaking. Lecture 2 [2] gives the corrected rank.")
    p.formula("k = ceil((m + 1)(1 − α))                 interval = [ f(x) − R[k],  f(x) + R[k] ]")
    p.p("R[k] is the kth smallest calibration error, with R[m + 1] = +∞. Including equality protects coverage in ties. At α = 0.10 and m = 50, the index is 46. With distinct errors this covers with probability 46/51. The statement averages over repeated samples at a fixed prediction time. It need not hold within each feature region or during the first days after a change.")
    p.sub("Which part of the distribution moves?")
    p.p("Lecture 2’s conformalized quantile regression lets the width depend on x. Lecture 3’s density ratios address a change in the law of X when the response law given X remains fixed. In our main jump experiment X retains its distribution, so those ratios are one. The regression itself changes. We keep the absolute error score fixed to isolate how forgetting changes the center and the radius.")
    p.sub("What the two proposed rules change")
    p.p("A shift in coefficients creates two different errors. At first, the model predicts poorly because it still reflects yesterday’s relationship. Once it adapts, the new fit can make yesterday’s observations look like outliers. Keeping those errors in the calibration set can then make the interval unnecessarily wide.")
    p.p("We ask two questions. Can a common start time remove outdated residuals as the regression adapts? If the new sample poorly represents one feature, how much old data must we restore to control extrapolation?")
    p.end()


def paper(c, r):
    p=Page(c,2,"The chosen paper")
    p.heading("2   The chosen paper")
    p.p("Barber, Candès, Ramdas and Tibshirani [1] separate two roles for weights. Fitting weights determine the regression coefficients. Calibration weights determine how far to extend the interval around the fitted value. Their nonexchangeable split method with weighted least squares (NexSplitCP+WLS) is the baseline here.")
    p.sub("2.1   The weighted split rule")
    p.p("Give historical calibration point i a fixed weight w(i) between 0 and 1. The unknown test score gets a unit of mass at +∞. Let W be the sum of the calibration weights. Equation (11) of [1] returns f(x) ± q, where q is the smallest cutoff satisfying")
    p.formula("sum of w(i) over scores R(i) ≤ q   ≥   (1 − α)(W + 1).")
    p.p("If no finite cutoff qualifies, q = +∞. Equal weights recover the corrected rank on page 1. With decay ρ = 0.99 the weight of a point a time steps old is ρ raised to a. An error 10 steps old retains 90.4% of unit weight. Even at age 100 it retains 36.6%.")
    p.table([["Method in Appendix F [1]","Regression fit","Calibration weights"],
             ["SplitCP+LS","Ordinary least squares","Uniform"],
             ["NexSplitCP+LS","Ordinary least squares","Geometric decay"],
             ["NexSplitCP+WLS","Weighted least squares","Geometric decay"]],
             [155,178,164],highlight=(3,),left=(0,1,2),rowh=22)
    p.caption("Table 1. The last two methods isolate what changes when the regression also discounts the past.")
    p.sub("2.2   The price of a distribution change")
    p.p("Let R denote the joint score vector, including the test score. Let R* be the vector after swapping calibration pair i with the test pair. Define d(i) as the total variation distance between the laws of R and R*, the largest difference in probability they assign to an event. Theorem 2 of [1] gives the marginal lower bound")
    p.formula("coverage   ≥   1 − α − (Σ w(i) d(i)) / (1 + W).")
    p.p("At most α of the normalized weight can lie strictly above the weighted quantile. The swap argument transfers this fact to the test point, paying at most d(i) for swap i. Under exchangeability the penalty vanishes. Under arbitrary drift it can be large. Small weights for distant observations help only if the recent scores are more comparable.")
    p.sub("2.3   The distinction from full conformal")
    p.p("Full conformal refits for each candidate response. For an order-sensitive fit, [1, §3.2] samples an index with normalized conformal weights, including the test point, and swaps its fitting tag with the test tag before fitting. The quantile retains the original weights. Split conformal fits on separate data, so the swap leaves the fit unchanged. This makes repeated one-step forecasts practical.")
    p.p("Lecture 4 [2] interprets full conformal as testing candidate responses using their score ranks. Lecture 5 replaces repeated candidate fits with leave-one-out fits (jackknife+) or K-fold fits (CV+). These reuse data but carry different worst-case bounds. Even under exchangeability, the standard jackknife+ lower bound is 1 − 2α [1, Appendix B].")
    p.end()


def proposal(c,r):
    p=Page(c,3,"Creative extension")
    p.heading("3   Creative extension")
    p.sub("3.1   Restart both fitting and calibration")
    p.p("Equation (14) of [1] suggests fitting after an estimated change. Older calibration errors can still inflate the radius under the new regression. Our <b>hard restart</b> uses the same cut for both steps. Number rows from 1. Fit on odd rows and calibrate on even rows. Before every prediction use only earlier rows.")
    p.p("After each odd arrival, compare the latest 12 odd rows with the 52 preceding them. Let P be the pooled residual sum of squares and S the sum from fitting the two windows separately by least squares. With four coefficients we compute a Chow statistic [3].")
    p.formula("F = ((P − S) / 4) / max(S / 56, 10^(-12))")
    p.p("Keep all rows until F first exceeds 8. Place the cut at the start of the last 12 odd rows. Advance it only at a new peak in that alarm run. A reading at or below 8 clears the peak and preserves the cut. The detector always scans the original odd stream. Overlapping windows make 8 a heuristic threshold. We compare 5 and 12 as controls.")
    p.sub("3.2   Retain information in a weak direction")
    p.p("If a feature barely varies after a cut, the new fit may assign it a very large coefficient. Let G be the full weighted training cross-product Σ w(i)x(i)x(i)′ and H the part from the cut onward. In both matrices, a row of age a has weight 0.99 raised to a. For positive definite G, define the smallest fraction of information retained along any nonzero direction v.")
    p.formula("r = min  (v′Hv) / (v′Gv)                         M = H + γ(G − H)")
    p.p("Our <b>guarded restart</b> multiplies every older fitting and calibration weight by γ. Recent weights stay unchanged. To keep at least a fraction κ of full information in every direction, choose")
    p.formula("γ = 0  if  r ≥ κ                  γ = (κ − r) / (1 − r)  otherwise.")
    p.p("<b>Proof.</b> For M the smallest ratio is γ + (1 − γ)r. Solving for the smallest feasible γ gives the rule. Thus M dominates κG as a quadratic form. Inverting reverses this order, so for every x, x′ inv(M) x ≤ x′ inv(G) x / κ. We set κ = 0.10 for a tenfold leverage cap and check 0.05 and 0.20. This bounds a design quantity. Forecast error can still be large. A singular full design falls back to the baseline.")
    p.p("<b>Example.</b> If a cut leaves just 1.24% of the full information in the weakest direction, γ = (0.10 − 0.0124) / (1 − 0.0124) ≈ 0.0887. Each older row regains 8.87% of its decayed weight. When r reaches 10%, the guarded rule becomes the hard rule.")
    p.sub("3.3   When does conformal validity survive?")
    p.p("Refit by weighted least squares and recompute every even-row error under this fit. Apply the page 2 cutoff. The first retained block has at least 11 even rows. In the worst case their ages are 2, 4, …, 22. Their mass is 9.77, above the 9 required for a finite 90% interval. Adding old weight preserves finiteness.")
    p.p("Condition on the past odd pairs. Both fits and both weight vectors are fixed. If the even pairs and the test pair remain exchangeable given these odd pairs, Theorem 2 applies conditionally. Averaging gives marginal coverage. For dependent streams we instead average the conditional swap penalty [1, §4.5]. Restoring old data can enlarge that penalty after a change.")
    p.end()


def replication(c,r):
    p=Page(c,4,"Results   /   Benchmark")
    p.heading("4   Results")
    p.sub("4.1   Reproducing the split experiment")
    p.p("For 200 independent paths of 2,000 rows each, start with four independent standard Gaussian features and independent unit Gaussian noise. Y is the linear predictor plus noise. All methods share draws and predict after 100 initial rows, giving 380,000 forecasts per setting per method. The baseline discounts both steps with ρ = 0.99 per original time step.")
    p.p("Set A = (2, 1, 0, 0), B = (0, −2, −1, 0) and C = (0, 0, 2, 1). As in [1, §5.1], the stable setting uses A. The jump setting uses A through time 500, B through 1,500 and C thereafter. Drift interpolates linearly from A to C. There is no intercept.")
    p.p("We add two tests. The <b>noise</b> test fixes A and changes noise standard deviation from 1 to 2.5 and back to 1 at the jump times. The <b>weak feature</b> test repeats the jump design while multiplying feature four by 0.01 for the first 40 rows after each jump, including when forming Y. We restore its scale at times 541 and 1,541. The detector never receives these times.")
    p.sub("4.2   Comparison with Appendix F")
    rows=[["Setting","Method","Paper cov.","Run cov.","Paper width","Run width"]]
    method={"split":"SplitCP+LS","weighted_ls":"NexSplitCP+LS","base":"NexSplitCP+WLS"}
    for row in r.replication:
        sc={"iid":"Stable","jumps":"Jumps","drift":"Drift"}[row["scenario"]]
        rows.append([sc, method[row["method"]],percent(float(row["paper_coverage"]),1),
                     percent(float(row["coverage"]),2),f"{float(row['paper_width']):.2f}",
                     f"{float(row['width']):.3f}"])
    p.table(rows,[60,119,74,68,87,79],highlight=(3,6,9),left=(0,1),rowh=19)
    p.caption("Table 2. Appendix F, Table 4 of [1], alongside the independent implementation. Shading identifies the main comparator. Width uses response units. Each entry averages over time and paths.")
    dc=max(abs(float(row["coverage_delta"])) for row in r.replication)
    dw=max(abs(float(row["width_delta"])) for row in r.replication)
    p.p(f"The largest absolute differences were {dc*100:.2f} percentage points in coverage and {dw:.3f} in width. The code follows the paper’s one-based odd/even split. The authors’ supplemental notebook [4] starts its Python index ranges at 1 and 2 and omits some rows. This difference and rounding preclude a bit-for-bit match.")
    p.sub("Evaluation and controls")
    p.p("Coverage counts both endpoints. Width is U − L. The interval score [5] charges 20 units per unit of distance outside a 90% interval. Smaller scores are better.")
    p.formula("Score = U − L + (2 / α) max(L − Y, 0, Y − U)")
    p.p("The 12 rules include three baselines, two single-step restarts, three hard thresholds, three information floors and fixed 10% retention. We report paired path differences ± 1.96 standard errors across 200 paths. Each approximate 95% Monte Carlo interval preserves dependence within paths and applies to one comparison.")
    p.end()


def main_results(c,r):
    p=Page(c,5,"Results   /   Simulated streams")
    p.heading("4.3   Average performance and recovery")
    p.p("We compare the paper’s weighted baseline with the hard restart and the guarded restart at κ = 0.10. Each cell below lists these methods in that order.")
    rows=[["Setting","Coverage (%)","Mean width","Mean interval score"]]
    for sc,label in zip(("iid","jumps","drift","noise","weak"),("Stable","Jumps","Drift","Noise","Weak feature")):
        values=np.stack([r.get(sc,m) for m in ("base","joint","guarded")])
        rows.append([label,"  /  ".join(f"{100*x:.2f}" for x in values[:,0]),
                     *["  /  ".join(f"{x:.3f}" for x in values[:,i]) for i in (1,2)]])
    p.table(rows,[85,142,134,136],highlight=(2,5),rowh=20.5)
    p.caption("Table 3. Weighted baseline / hard restart / guarded restart, averaged over time and 200 paths. The weak feature changes scale for just 80 of the 1,900 forecast times per path.")
    base,hard,g=[r.get("jumps",m) for m in ("base","joint","guarded")]
    d,lo,hi=r.delta["jumps","joint","all","width"]
    p.p(f"After coefficient jumps the hard rule cut width by {effect(base[1],hard[1])}. The paired change was {d:.3f} [{lo:.3f}, {hi:.3f}]. The guarded rule cut width by {effect(base[1],g[1])}. On stable and drifting paths the detector raised alarms on only {r.detect('iid')[0]} and {r.detect('drift')[0]} of 200 paths, respectively. With no cut all three rules coincide. Under a pure noise change, alarms on {r.detect('noise')[0]} paths produced wider intervals without a corresponding score improvement.")
    p.sub("Coverage just after a coefficient change")
    key(p,[(0,("Weighted baseline",blue)),(141,("Hard restart",rust)),(258,("Guarded restart",teal))])
    curves=[(r.events(m),col) for m,col in [("base",blue),("joint",rust),("guarded",teal)]]
    for k, (hdr,ticks) in enumerate([("Coverage",[.2,.4,.6,.8,1.]),("Mean width",[0,3,6,9,12])]):
        plot(p,L+k*(D/2+7),p.y,D/2-6,161,np.arange(10,201,10),
             [(curve[:,k],col) for curve,col in curves],[10,50,100,150,200],ticks,
             (10,200),hdr,"Steps after change",k==0,.9 if k==0 else None)
    p.y+=169
    p.caption("Figure 1. Each point ends a ten-step block averaged across both coefficient jumps on 200 paths. The dashed line marks 90%. The restart curves nearly overlap after the first few blocks.")
    early=[r.get("jumps",m,"1-20")[0] for m in ("base","joint","guarded")]
    p.p(f"The boundary moved within 100 steps after {len(r.delays())} of 400 jumps. The median delay was {np.median(r.delays()):g} steps. During steps 1–20, coverage was {percent(early[0],1)}, {percent(early[1],1)} and {percent(early[2],1)}, respectively. Even a successful restart cannot fix predictions made before the detector reacts.")
    p.sub("Does each part of the hard restart help?")
    p.p(f"On jump paths, resetting only the fit scored {r.get('jumps','fit_only')[2]:.3f}. The new fit still scored old calibration pairs. Resetting only calibration scored {r.get('jumps','cal_only')[2]:.3f} because the center lagged. Resetting both scored {hard[2]:.3f}. At thresholds 5 and 12 the combined scores were {r.get('jumps','joint_5')[2]:.3f} and {r.get('jumps','joint_12')[2]:.3f}. The small advantage at 5 came with wider stable intervals.")
    p.end()


def mechanism(c,r):
    p=Page(c,6,"Results   /   Loss of information")
    p.heading("4.4   When a weak feature returns")
    p.p("In the weak-feature test, the first 40 observations after a jump contain little information about the fourth coefficient. At the very next prediction, feature four returns to its original scale. A large fitted coefficient can shift the center far outside the range suggested by recent calibration errors. This can happen even when the overall coverage in Table 3 looks reassuring.")
    rows=[["Method","Hits / 400","Coverage","Width","Score","Score, 41–50"]]
    for m,label in [("base","Weighted baseline"),("joint","Hard restart"),("fixed","Fixed 10% retention"),
                    ("guarded_0.05","Guarded, κ = 0.05"),("guarded","Guarded, κ = 0.10"),
                    ("guarded_0.2","Guarded, κ = 0.20")]:
        cv,w,s=r.get("weak",m,"41-41")
        rows.append([label,str(round(cv*400)),percent(cv),f"{w:.3f}",f"{s:.3f}",
                    f"{r.get('weak',m,'41-50')[2]:.3f}"])
    p.table(rows,[132,71,71,60,61,102],highlight=(2,5),rowh=20)
    p.caption("Table 4. First return at step 41, pooled over times 541 and 1,541 on 200 paths. The final column averages ten steps starting at that return. Fixed retention uses γ = 0.10 even when the recent fit is well supported.")
    d,lo,hi=r.contrast["weak","joint","41-41","coverage"]
    g=r.get("weak","guarded","41-41")
    h=r.get("weak","joint","41-41")
    p.p(f"Guarding raised first-return coverage by {100*d:.2f} percentage points [{100*lo:.2f}, {100*hi:.2f}]. The mean width rose from {h[1]:.2f} to {g[1]:.2f}. The score fell from {h[2]:.2f} to {g[2]:.2f} because the hard fit sometimes missed by a large distance. A 0.05 floor scored better at this step. We chose 0.10 for its leverage cap.")
    p.p("In the first path at time 1,541 the hard interval [−12.35, −7.20] missed Y = −0.543. The guarded interval [−5.98, 0.81] covered, as did the baseline [−3.11, 4.58]. The hard fit put the center near −9.78. Widening its interval by two units alone would still have missed. The guard also changed the center.")
    p.sub("How extreme must the loss of variation be?")
    sv={(float(x["scale"]),x["method"]):x for x in r.sensitivity}
    rows=[["Scale of feature 4","Baseline","Hard","Guarded","Gain in points [95% interval]"]]
    for k in (.01,.05,.1,.25,.5,1.):
        cg,ch=sv[k,"guarded"],sv[k,"joint"]
        gain=100*(float(cg["coverage"])-float(ch["coverage"]))
        rows.append([percent(k,0),*[percent(float(sv[k,m]["coverage"])) for m in ("base","joint","guarded")],
                     f"{gain:+.2f}  [{100*float(cg['low95']):+.2f}, {100*float(cg['high95']):+.2f}]"])
    p.table(rows,[106,64,63,71,193],highlight=(1,6),rowh=20)
    p.caption("Table 5. First-return coverage over six matched feature scales. The last column compares guarded with hard. A separate singular value decomposition (SVD) recomputes each forecast and detector on the same draws. At 100% the feature never shrinks.")
    gfix,lf,hf=r.contrast["jumps","fixed","all","score"]
    p.p("At 50% scale the hard rule already covered 92.00% with a better score than guarded (5.89 versus 6.28). At 1%, fixed retention scored 7.69, close to the guard. The score difference was 0.07 [−0.13, 0.27]. The stressed return alone does not distinguish those two remedies.")
    p.p(f"At full scale both restarts cover 371 returns. Hard is narrower. On ordinary jump paths the guard activates on {sum(int(a['protected_steps']) for a in r.alarms if a['scenario']=='jumps'):,} of 380,000 forecasts and otherwise uses the hard rule. Its mean score minus fixed retention was {gfix:.3f} [{lf:.3f}, {hf:.3f}]. A negative value favors restoring history only when needed.")
    p.end()


def electricity(c,r):
    p=Page(c,7,"Results   /   Real data")
    p.heading("4.5   Two real prediction tasks")
    p.p("<b>Electricity.</b> We predict normalized transfer between New South Wales and Victoria from both states’ prices and demand [6]. Following [4], we remove 17,760 initial rows and retain the six half-hour slots from 09:00 up to noon. This gives 3,444 rows. We use split conformal on the task that [1] studied with full conformal. One shuffle of all rows checks the effect of time order.")
    p.p("<b>Bicycle rentals.</b> On 731 days of Capital Bikeshare data from 2011–2012 [7], we estimate daily rentals given observed temperature, humidity and wind speed, plus an intercept. The model never sees the counts of casual or registered users. This is same-day prediction conditional on weather. Both chronological tasks reserve the first 100 rows for initialization.")
    rows=[["Series","Method","Coverage","Misses","Width","Score"]]
    for sc,label,n in [("electricity","Electricity",3344),("permuted","Shuffled",3344),("bikes","Rentals",631)]:
        for m,name in [("base","Weighted baseline"),("joint","Hard restart"),("guarded","Guarded restart")]:
            cov,w,s=r.get(sc,m)
            rows.append([label,name,percent(cov),str(round((1-cov)*n)),f"{w:,.1f}" if sc=="bikes" else f"{w:.3f}",
                         f"{s:,.1f}" if sc=="bikes" else f"{s:.3f}"])
    p.table(rows,[85,134,77,58,70,73],left=(0,1),highlight=(3,6,9),rowh=20)
    p.caption("Table 6. All forecasts, including extreme misses. Width and score use normalized transfer units for electricity and counts for rentals. Each row describes one path. The shuffled order serves as a control.")
    p.sub("Recovering coverage still leaves costly mistakes")
    a,b,g=[r.get("electricity",m) for m in ("base","joint","guarded")]
    _,fraction,extreme=r.electricity()
    p.p(f"Electricity produced {r.detect('electricity')[2]} alarm runs in order and {r.detect('permuted')[2]} after shuffling. In order, the hard rule missed {round(3344*(a[0]-b[0]))} more responses than the baseline. Five forecasts accounted for {percent(fraction,1)} of its net score increase. The guard made {round(3344*(g[0]-b[0]))} fewer misses than hard, while using {effect(a[1],g[1])} less width than the baseline. Yet its mean score was {(g[2]/a[2]-1)*100:.1f}% higher than the baseline’s.")
    ix=int(extreme[0,0])-101
    ss=[r.series["electricity",m][ix,3] for m in ("base","joint","guarded")]
    p.p(f"At time {ix+101:,}, the largest score increase from a hard reset, scores were {ss[0]:.2f} for the baseline, {ss[1]:.2f} for hard and {ss[2]:.2f} for guarded. The guard reduced the penalty substantially but still missed. If the cost of an error grows with distance, we prefer the baseline here.")
    p.p("The 10% floor restored some old weight at 2,264 of the 3,344 ordered forecasts and only four after shuffling. In time order, a 5% floor covered 90.46% with score 0.791. A 20% floor covered 91.75% with score 0.730. The gain over a hard restart persisted across those choices.")
    p.sub("A separate series tests the limits of the rule")
    p.p("Guarded intervals covered 566 of 631 rental days, two hits short of the 568 needed to reach 90%. Increasing the floor to 0.20 gave "+percent(r.get("bikes","guarded_0.2")[0])+" coverage and increased mean width to "+f"{r.get('bikes','guarded_0.2')[1]:,.0f} rentals. Choosing that floor after inspecting the series would make it a tuning sample. A future period would be needed for evaluation.")
    p.end()


def conclusion(c,r):
    p=Page(c,8,"Conclusion and references")
    p.heading("5   Conclusion and future work")
    p.p("Restarting both steps helped after large, separated regression changes. With little recent variation, the new center could be unreliable. The guard traded width for bounded leverage. Its benefit was largest when a weak predictor returned. Whole-path averages hid that effect.")
    p.sub("Limits of this evidence")
    p.p("The stress test deliberately creates a weak direction. Its six levels reuse noise and features across comparisons. The 400 return events come from 200 paths. On electricity the hard restart’s poor performance motivated the guard, so that series is exploratory evidence. On the separate rental task the guard still missed the coverage target. Neither experiment establishes a general ranking across markets.")
    p.p("A floor cannot detect the first change or repair arbitrary dependence. It can keep stale observations after a genuine change. The conditional swap penalty may then increase. Conditioning on the fitting rows also requires fixing the method without selecting thresholds from the calibration labels used in that prediction.")
    p.sub("Computation and next experiment")
    p.p("With p predictors, whitening the cross-products and finding the smallest eigenvalue costs O(p³) per update. Sorting m calibration scores costs O(m log m) per forecast. For a longer stream, test a bounded history against exact sorting. On fresh data, compare the guard to ridge regression and choose the floor on an earlier training period. Track both the first return and the cost of late misses.")
    p.sub("Reproduction and demonstration")
    p.p("The scripts run.py and sensitivity.py use seed 12345. The electricity permutation uses 98765. The offline demonstration uses the first path. Tables 3–5 use all 200 paths. The tests compare batched fits to separate least-squares fits, check that changing future labels has no effect and verify that the protection rule is invariant to changes of feature units.")
    p.heading("References")
    def cite(num, body):
        p.text(L,p.y+10,f"[{num}]","SansB",11,teal)
        p.p(body,6,"Sans",ink,13.5,left=24)
    cite(1,'R. F. Barber, E. J. Candès, A. Ramdas and R. J. Tibshirani (2023). <i>Conformal Prediction Beyond Exchangeability.</i> arXiv:2202.13415v5, §§2–5 and Appendices A, B and F. <link color="#006D66" href="https://arxiv.org/abs/2202.13415v5">arxiv.org/abs/2202.13415v5</link>')
    cite(2,'Learning Systems. <i>Course lectures 1–5.</i> Lecture 1, pp. 1–10. Lecture 2, pp. 1–13 and 25–32. Lecture 3, pp. 1–11. Lecture 4, pp. 21–30. Lecture 5, pp. 3–19.')
    cite(3,'G. C. Chow (1960). Tests of equality between sets of coefficients in two linear regressions. <i>Econometrica</i> 28(3), 591–605. <link color="#006D66" href="https://doi.org/10.2307/1910133">doi.org/10.2307/1910133</link>')
    cite(4,'Barber et al. <i>Companion notebooks for [1].</i> Electricity preprocessing and supplemental simulation settings. <link color="#006D66" href="https://rinafb.github.io/code/nonexchangeable_conformal.zip">rinafb.github.io/code/nonexchangeable_conformal.zip</link>')
    cite(5,'T. Gneiting and A. E. Raftery (2007). Strictly proper scoring rules, prediction, and estimation. <i>Journal of the American Statistical Association</i> 102(477), 359–378, Eq. 43. <link color="#006D66" href="https://doi.org/10.1198/016214506000001437">doi.org/10.1198/016214506000001437</link>')
    cite(6,'M. Harries (1999). <i>Splice-2 comparative evaluation: Electricity pricing.</i> ELEC2, normalized by A. Bifet. OpenML dataset 151, file 2419. <link color="#006D66" href="https://www.openml.org/d/151">openml.org/d/151</link>')
    cite(7,'H. Fanaee-T (2013). <i>Bike Sharing.</i> UCI Machine Learning Repository. Daily weather and rental counts, CC BY 4.0. <link color="#006D66" href="https://doi.org/10.24432/C5W894">doi.org/10.24432/C5W894</link>')
    p.end()


def build(folder, dest):
    r=Results(folder)
    r.sensitivity=list(records(folder,"sensitivity"))
    if r.detect("jumps")[1]!=200:
        raise ValueError("The report describes the reference experiment with 200 trials.")
    c=Canvas(str(dest),pagesize=A4,invariant=True)
    c.setTitle(title)
    c.setAuthor("Learning Systems")
    for section in [intro,paper,proposal,replication,main_results,mechanism,electricity,conclusion]:
        section(c,r)
    c.save()


if __name__=="__main__":
    build(HERE / "results", sys.argv[1] if len(sys.argv)>1 else HERE/"report.pdf")
