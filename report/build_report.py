"""Build report/project_journey.pdf from the saved results and figures.

Run from the repo root:  .venv/bin/python report/build_report.py
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "project_journey.pdf"

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=18, spaceBefore=6, spaceAfter=8)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=14, spaceBefore=10, spaceAfter=4, keepWithNext=1)
H3 = ParagraphStyle("H3", parent=ss["Heading3"], fontSize=11.5, spaceBefore=8, spaceAfter=2, keepWithNext=1)
BODY = ParagraphStyle("B", parent=ss["BodyText"], fontSize=10, leading=13.5)
BUL = ParagraphStyle("BU", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=1)
BUL2 = ParagraphStyle("BU2", parent=BUL, leftIndent=26, bulletIndent=16)
CAP = ParagraphStyle("C", parent=BODY, fontSize=9, textColor=colors.HexColor("#444444"),
                     spaceBefore=2, spaceAfter=8)
CELL = ParagraphStyle("CELL", parent=BODY, fontSize=8.5, leading=10.5)
TITLE = ParagraphStyle("T", parent=H1, fontSize=24, leading=30, spaceAfter=4)

class Story(list):
    """Keeps each heading on the same page as the block that follows it."""
    pending = []

    def append(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("H1", "H2", "H3"):
            self.pending.append(f)
            return
        if self.pending and not isinstance(f, (Spacer, PageBreak)):
            inner = f._content if isinstance(f, KeepTogether) else [f]
            f = KeepTogether(self.pending + list(inner))
            self.pending = []
        elif self.pending and isinstance(f, PageBreak):
            super().extend(self.pending)
            self.pending = []
        super().append(f)


story = Story()

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
pdfmetrics.registerFont(TTFont("Uni", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"))
FORM = ParagraphStyle("F", parent=BODY, fontName="Uni", fontSize=11, leading=16, alignment=1,
                      backColor=colors.HexColor("#F4F6F8"), borderPadding=5, spaceBefore=4, spaceAfter=8)
TERM = ParagraphStyle("TERM", parent=BUL, fontName="Uni")


def formula(t):
    story.append(Paragraph(t, FORM))
    story.append(Spacer(1, 2))


def terms(items):
    story.append(Paragraph("<b>Where:</b>", BODY))
    for it in items:
        story.append(Paragraph(it, TERM, bulletText="\u2022"))
    story.append(Spacer(1, 4))


def what(t):
    story.append(Paragraph(f"<b>What it does:</b> {t}", BODY))
    story.append(Spacer(1, 3))

W = A4[0] - 4 * cm  # usable width


def h1(t): story.append(Paragraph(t, H1))
def h2(t): story.append(Paragraph(t, H2))
def h3(t): story.append(Paragraph(t, H3))
def p(t): story.append(Paragraph(t, BODY)); story.append(Spacer(1, 3))


def bullets(items):
    for it in items:
        if isinstance(it, (list, tuple)):
            for sub in it:
                story.append(Paragraph(sub, BUL2, bulletText="-"))
        else:
            story.append(Paragraph(it, BUL, bulletText="•"))
    story.append(Spacer(1, 4))


def table(rows, widths=None, bold_rows=()):
    data = [[Paragraph(str(c), CELL) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    st = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF5")),
          ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C2CC")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    for r in bold_rows:
        st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#FFF6DB")))
    t.setStyle(TableStyle(st))
    story.append(KeepTogether([t]))
    story.append(Spacer(1, 6))


def fig(path, caption, max_h=11 * cm, width=W):
    path = FIG / path
    iw, ih = ImageReader(str(path)).getSize()
    w = width
    h = w * ih / iw
    if h > max_h:
        h = max_h
        w = h * iw / ih
    story.append(KeepTogether([Image(str(path), width=w, height=h),
                               Paragraph(caption, CAP)]))


def takeaway(t):
    story.append(Paragraph(f"<b>Takeaway:</b> {t}", BODY))
    story.append(Spacer(1, 6))


def model_results(rows):
    """rows: (target, version, MAE, MSE, R2)"""
    table([["Target", "Version", "MAE", "MSE", "R²"]] + list(rows),
          widths=[2.2 * cm, 4.6 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm])


def settings(rows):
    table([["Setting", "Target", "Before", "After", "Why"]] + list(rows),
          widths=[2.6 * cm, 1.6 * cm, 1.8 * cm, 1.8 * cm, 9.2 * cm])


# ---------------------------------------------------------------- title
story.append(Spacer(1, 3 * cm))
story.append(Paragraph("Predicting power and data rate in a 6G NOMA network with machine learning", TITLE))
story.append(Spacer(1, 6))
p("The whole project journey: the data, the five models, the tuning, the two extra scenarios, and what we found.")
story.append(Spacer(1, 1 * cm))
p("<b>How to read this document</b>")
bullets([
    "Each part starts with what we did, then the results, then the plots",
    "Results are on the <b>validation</b> set (used while tuning) unless a table says <b>test</b> (kept aside until the very end)",
    "We judge every model on three error numbers, always together:",
    ["<b>MAE</b>: the average size of the error. Lower is better",
     "<b>MSE</b>: the average of the squared errors. Big misses count much more. Lower is better",
     "<b>R²</b>: how much of the ups and downs in the real values the model explains. 1 is perfect, 0 is useless"],
    "Power is in watts (the main project shares 40 W). Data rate is in bits per second per hertz",
])
p("<b>The three error formulas</b>")
formula("MAE = (1/n) \u03a3<sub>i=1..n</sub> |y<sub>i</sub> \u2212 \u0177<sub>i</sub>|")
formula("MSE = (1/n) \u03a3<sub>i=1..n</sub> (y<sub>i</sub> \u2212 \u0177<sub>i</sub>)<super>2</super>")
formula("R\u00b2 = 1 \u2212 \u03a3 (y<sub>i</sub> \u2212 \u0177<sub>i</sub>)<super>2</super> / \u03a3 (y<sub>i</sub> \u2212 \u03bc)<super>2</super>")
terms([
    "n = the number of rows we check",
    "y<sub>i</sub> = the real value for row i",
    "\u0177<sub>i</sub> = the model's prediction for row i",
    "\u03bc = the average of all the real values",
    "|y<sub>i</sub> \u2212 \u0177<sub>i</sub>| = how far off the prediction is, ignoring the sign",
    "(y<sub>i</sub> \u2212 \u0177<sub>i</sub>)<super>2</super> = the miss squared, so a big miss counts much more than a small one",
    "In R\u00b2, the top part is the model's total error and the bottom part is the error of just guessing the average every time. If the model is perfect the top is 0 and R\u00b2 = 1",
])
story.append(PageBreak())

# ---------------------------------------------------------------- 1. project
h1("1. What the project is")
p("In this step we explain the idea behind the project and what we want to find out.")
fig("overview.png", "The project plan: the network, the dataset, the five models, and what we measure for each.",
    max_h=13.5 * cm)
h2("The goal")
bullets([
    "6G networks will serve many users at the same time with very little delay",
    "NOMA (non-orthogonal multiple access) lets two users share the same time and frequency. Each one gets a different share of the power",
    "Working out the right power split and the data rate each user gets takes heavy maths for every new situation",
    "Our idea: train a machine learning model on examples, so it can give the answer almost instantly",
    "We want to find out:",
    ["Which model is the most accurate?",
     "Which model gives the fastest answer?",
     "Which model is the best balance for real-time use?",
     "Does tuning help, and by how much?"],
])
story.append(PageBreak())

# ---------------------------------------------------------------- 2. main data
h1("2. The main dataset")
p("In this step we explain how we made the dataset, the limits we set, and how the values vary.")
h2("The setup")
bullets([
    "One tower and two users on a straight line",
    "We generate 10,000 rows with code. Each row is one random placement of the two users",
    "Each row has 8 inputs (what the model sees) and 4 outputs (what the model predicts)",
])
h2("Why we chose the tower")
bullets([
    "The course sample file has one tower serving two users, so we started from the same setup",
    "It is the standard, simplest NOMA case: one transmitter, two users sharing it",
    "Starting simple lets us compare the five models fairly before making the network harder",
    "The drone and satellite come in later, in the scenarios (part 4)",
])
h2("The limits we set")
table([
    ["Value", "Limit", "Why"],
    ["Total tower power", "40 W", "Taken from the course sample file"],
    ["Noise", "1e-9 W", "Taken from the course sample file"],
    ["User position", "1 to 30 (distance from the tower)", "Keeps both users inside one tower's area"],
    ["Path loss", "38.3 · log10(distance) + 66.2 dB", "Formula fitted to the sample file. Signal lost on the way grows with distance"],
    ["Weaker user's share", "50% to 90% of the power", "The user further away needs more power to be heard. NOMA always gives the weaker user the bigger share"],
    ["Fading values per row", "500", "The rate is averaged over 500 random fading values, which gives the ergodic (average) rate"],
], widths=[3.3 * cm, 5.2 * cm, 8.5 * cm])
h2("The inputs and outputs")
bullets([
    "Inputs (8), for each user:",
    ["position: how far the user is from the tower",
     "small-scale fading: quick random changes in signal strength, from buildings and movement",
     "path loss: how much signal is lost on the way",
     "channel gain: how much of the sent signal actually reaches the user"],
    "Outputs (4):",
    ["Power_User1 and Power_User2: the share of the 40 W each user gets",
     "Ergodic_Rate_User1 and Ergodic_Rate_User2: each user's average data speed"],
])
h2("How the values vary")
table([
    ["Column", "Min", "Max", "Average", "What it means"],
    ["Position", "1", "30", "15.5", "Users are spread evenly along the line"],
    ["Fading (dB)", "-45", "10", "-2.5", "Mostly small changes, with a few deep drops"],
    ["Path loss (dB)", "66", "123", "108", "Higher for users far from the tower"],
    ["Power (W)", "4", "36", "20", "The two powers always add up to 40"],
    ["Ergodic rate", "0.014", "10.2", "0.78", "Most users get a low rate. A user very close to the tower gets a high one"],
], widths=[3 * cm, 1.6 * cm, 1.6 * cm, 2 * cm, 8.8 * cm])
takeaway("a clean, realistic dataset with one tower, where power depends mostly on which user is further away.")
story.append(PageBreak())

# ---------------------------------------------------------------- 3. models
h1("3. The five models")
p("In this step we explain what we did with each model, and the results before and after tuning.")
h2("What every model notebook does")
bullets([
    "Split the 10,000 rows: 70% to train, 15% to validate (check while tuning), 15% to test (final check)",
    "Rescale the inputs so they are all on a similar scale",
    "Train the model with its default settings (untuned) and score it",
    "Tuning: try many settings with a grid search. Each setting is scored 5 times on different parts of the training data (5-fold cross-validation), and the one with the lowest MAE wins",
    "Train again with the best settings (tuned) and score it",
    "Run a final check on the test set",
    "Train one model for power and a separate one for rate",
])

# RF
h2("3.1 Random Forest")
what("builds many decision trees, each on a random part of the data, and averages their answers. Averaging cancels out the mistakes of single trees.")
formula("\u0177 = (1/B) \u03a3<sub>b=1..B</sub> T<sub>b</sub>(x)")
terms([
    "\u0177 = the forest's prediction",
    "x = the inputs for one row (positions, fading, path loss, channel gain)",
    "B = the number of trees. In code: <font name='Courier'>n_estimators</font>",
    "T<sub>b</sub>(x) = the answer from tree number b. How deep each tree grows is <font name='Courier'>max_depth</font>, and the fewest rows allowed in a leaf is <font name='Courier'>min_samples_leaf</font>",
])
bullets([
    "Extra: we checked which inputs the trees rely on most",
    "Extra: we tried one forest for all 4 outputs. It was about as accurate and trained faster (2.8 s vs 4.9 s)",
])
h3("Results")
model_results([
    ["Power", "Before tuning", "0.1042", "0.0620", "0.9996"],
    ["Power", "After tuning", "0.0993", "0.0567", "0.9996"],
    ["Power", "Test (final check)", "0.1097", "0.0555", "0.9996"],
    ["Rate", "Before tuning", "0.0251", "0.0070", "0.9969"],
    ["Rate", "After tuning", "0.0249", "0.0069", "0.9970"],
    ["Rate", "Test (final check)", "0.0261", "0.0073", "0.9971"],
])
h3("What tuning changed")
settings([
    ["n_estimators (trees)", "Both", "100", "400", "More trees average out more random mistakes, so the result is steadier"],
    ["max_depth", "Power", "no limit", "20", "Depth 20 scored the same as no limit, and stops trees growing needlessly deep"],
])
takeaway("Random Forest was already very good before tuning. Tuning only cut the power MAE by 4.7%.")
fig("main/main_01_random_forest_01.png", "Before tuning: predicted vs actual. Points on the diagonal line are perfect predictions.")
fig("main/main_01_random_forest_02.png", "After tuning: predicted vs actual. The points sit tightly on the line.")
fig("main/main_01_random_forest_03.png", "Which inputs the forest relies on. Path loss and position matter most, because they say which user is further away.")
fig("main/main_01_random_forest_04.png", "Every setting tried in the grid search: error against training time.")

# XGB
h2("3.2 XGBoost")
what("builds trees one after another. Each new tree learns the mistakes left by the trees before it, and adds a small fix.")
formula("\u0177<super>(k)</super> = \u0177<super>(k\u22121)</super> + \u03b7 \u00b7 f<sub>k</sub>(x)")
formula("Objective = \u03a3<sub>i</sub> (y<sub>i</sub> \u2212 \u0177<sub>i</sub>)<super>2</super> + \u03a3<sub>k</sub> ( \u03b3T<sub>k</sub> + \u00bd \u03bb \u2016w<sub>k</sub>\u2016<super>2</super> )")
terms([
    "\u0177<super>(k)</super> = the prediction after k trees. The final prediction uses all K trees. In code: K = <font name='Courier'>n_estimators</font>",
    "f<sub>k</sub>(x) = the fix that tree k adds",
    "\u03b7 = the learning rate: how big each fix is. In code: <font name='Courier'>learning_rate</font>",
    "The first part of the objective is the error. XGBoost wants it small",
    "T<sub>k</sub> = the number of leaves in tree k, and \u03b3 = the cost of each extra leaf",
    "w<sub>k</sub> = the values in tree k's leaves, and \u03bb = how much big leaf values are punished. In code: <font name='Courier'>reg_lambda</font>",
    "Each tree's depth is <font name='Courier'>max_depth</font>, and the share of rows each tree sees is <font name='Courier'>subsample</font>",
])
h3("Results")
model_results([
    ["Power", "Before tuning", "0.2231", "0.1565", "0.9990"],
    ["Power", "After tuning", "0.1145", "0.0432", "0.9997"],
    ["Power", "Test (final check)", "0.1211", "0.0499", "0.9997"],
    ["Rate", "Before tuning", "0.0294", "0.0065", "0.9972"],
    ["Rate", "After tuning", "0.0244", "0.0048", "0.9979"],
    ["Rate", "Test (final check)", "0.0264", "0.0069", "0.9973"],
])
h3("What tuning changed")
settings([
    ["learning_rate", "Both", "0.3", "0.05", "Smaller fixes per tree, so the model learns more carefully and makes fewer big mistakes"],
    ["n_estimators (trees)", "Power", "100", "500", "Smaller fixes need more trees to reach the answer"],
    ["n_estimators (trees)", "Rate", "100", "200", "Rate needed fewer extra trees than power to reach its best score"],
    ["max_depth", "Both", "6", "7", "Slightly deeper trees can capture more detail in the data"],
    ["subsample", "Both", "1.0", "0.8", "Each tree sees a random 80% of rows, so the trees do not all copy the same patterns"],
])
takeaway("tuning helped XGBoost a lot: power MAE dropped by 48.7% and rate MAE by 16.9%.")
fig("main/main_02_xgboost_01.png", "Before tuning: predicted vs actual.")
fig("main/main_02_xgboost_02.png", "Error and training time, before and after tuning.")
fig("main/main_02_xgboost_03.png", "After tuning: predicted vs actual.")

# SVR
h2("3.3 SVR (Support Vector Regression)")
what("fits a smooth curve through the data. Small errors inside a band around the curve are ignored, and only bigger errors are punished.")
formula("minimise  \u00bd \u2016w\u2016<super>2</super> + C \u03a3<sub>i</sub> (\u03be<sub>i</sub> + \u03be<sub>i</sub>*)   so that  |y<sub>i</sub> \u2212 f(x<sub>i</sub>)| \u2264 \u03b5 + \u03be<sub>i</sub>")
formula("f(x) = \u03a3<sub>i</sub> (\u03b1<sub>i</sub> \u2212 \u03b1<sub>i</sub>*) K(x<sub>i</sub>, x) + b,    K(x<sub>i</sub>, x) = exp(\u2212\u03b3 \u2016x<sub>i</sub> \u2212 x\u2016<super>2</super>)")
terms([
    "f(x) = the curve's prediction for a row",
    "\u2016w\u2016<super>2</super> = how bendy the curve is. Keeping it small keeps the curve smooth",
    "\u03b5 = the width of the band where errors are ignored. In code: <font name='Courier'>epsilon</font>",
    "\u03be<sub>i</sub>, \u03be<sub>i</sub>* = how far a point falls outside the band, above or below",
    "C = how much those outside errors are punished. In code: <font name='Courier'>C</font>",
    "x<sub>i</sub> = the training rows that matter (the support vectors), with weights \u03b1<sub>i</sub> \u2212 \u03b1<sub>i</sub>*, and b = a constant shift",
    "K = the kernel: how similar two rows are. \u03b3 sets how far each training row reaches. In code: <font name='Courier'>gamma</font>",
])
bullets([
    "Extra: we tried larger C values. They gave a small gain but took far longer to train, so we kept C = 100",
])
h3("Results")
model_results([
    ["Power", "Before tuning", "0.8134", "1.9147", "0.9878"],
    ["Power", "After tuning", "0.2926", "0.3000", "0.9981"],
    ["Power", "Test (final check)", "0.3556", "0.6872", "0.9955"],
    ["Rate", "Before tuning", "0.0817", "0.0535", "0.9762"],
    ["Rate", "After tuning", "0.0419", "0.0297", "0.9867"],
    ["Rate", "Test (final check)", "0.0540", "0.0509", "0.9800"],
])
h3("What tuning changed")
settings([
    ["C", "Power", "1", "100", "Punishes errors more, so the curve follows the data more closely"],
    ["C", "Rate", "1", "10", "A medium punishment worked best for rate. Higher values started to overfit"],
    ["epsilon", "Both", "0.1", "0.01", "Ignores only very small errors, so the curve is fitted more precisely"],
    ["gamma", "Rate", "scale", "0.1", "Sets how far each training point reaches. 0.1 gave the rate curve the right amount of bend"],
])
takeaway("SVR gained the most from tuning: power MAE dropped by 64% and rate MAE by 48.7%. It is still behind the tree models.")
fig("main/main_03_svr_01.png", "Before tuning: predicted vs actual. The points spread away from the line.")
fig("main/main_03_svr_02.png", "After tuning: predicted vs actual. Much closer to the line.")
fig("main/main_03_svr_03.png", "Extra: error and training time as C grows. Training time climbs fast for a small gain.")
fig("main/main_03_svr_04.png", "Extra: the tuned setting vs the best larger-C setting.")

# KNN
h2("3.4 KNN (K-Nearest Neighbours)")
what("finds the k training rows most similar to the new row, and averages their answers. It does no real training, it just remembers the data.")
formula("\u0177 = \u03a3<sub>i=1..k</sub> w<sub>i</sub> y<sub>i</sub> / \u03a3<sub>i=1..k</sub> w<sub>i</sub>")
formula("d(x, x<sub>i</sub>) = ( \u03a3<sub>j</sub> |x<sub>j</sub> \u2212 x<sub>ij</sub>|<super>p</super> )<super>1/p</super>")
terms([
    "k = how many neighbours are used. In code: <font name='Courier'>n_neighbors</font>",
    "y<sub>i</sub> = the real value of neighbour i",
    "w<sub>i</sub> = how much neighbour i counts. 1 for all of them (<font name='Courier'>weights='uniform'</font>), or 1/d so closer rows count more (<font name='Courier'>weights='distance'</font>)",
    "d = the distance between the new row x and training row x<sub>i</sub>, adding up the gaps in each input j",
    "p = the type of distance. p = 1 adds the plain gaps, p = 2 is the straight-line distance. In code: <font name='Courier'>p</font>",
])
bullets([
    "Extra: we removed the fading columns. Power MAE dropped from 0.48 to 0.10, because fading is random noise that makes rows look less alike",
    "Extra: one KNN for all 4 outputs gave the same scores as separate ones",
])
h3("Results")
model_results([
    ["Power", "Before tuning", "0.6398", "1.3459", "0.9914"],
    ["Power", "After tuning", "0.4768", "0.7845", "0.9950"],
    ["Power", "Test (final check)", "0.4866", "0.8118", "0.9947"],
    ["Rate", "Before tuning", "0.0857", "0.0597", "0.9736"],
    ["Rate", "After tuning", "0.0710", "0.0464", "0.9795"],
    ["Rate", "Test (final check)", "0.0777", "0.0530", "0.9792"],
])
h3("What tuning changed")
settings([
    ["n_neighbors (k)", "Power", "5", "9", "Averaging over more neighbours smooths out the noise from fading"],
    ["n_neighbors (k)", "Rate", "5", "7", "A few more neighbours helped rate, but not as many as power needed"],
    ["weights", "Both", "uniform", "distance", "Closer neighbours count more, since they are the most similar rows"],
    ["p", "Both", "2", "1", "Measures distance by adding up the gaps in each input, instead of the straight-line distance. This worked better here"],
])
takeaway("tuning cut KNN's power MAE by 25.5% and rate MAE by 17.1%, but it is still the least accurate on power.")
fig("main/main_04_knn_01.png", "Before tuning: predicted vs actual.")
fig("main/main_04_knn_02.png", "After tuning: predicted vs actual.")
fig("main/main_04_knn_03.png", "Every setting tried in the grid search: error against time.")

# Stacking
h2("3.5 Stacking")
what("combines Random Forest, XGBoost and KNN. A simple model called Ridge learns how much to trust each one.")
formula("\u0177 = w<sub>0</sub> + w<sub>1</sub> \u0177<sub>RF</sub> + w<sub>2</sub> \u0177<sub>XGB</sub> + w<sub>3</sub> \u0177<sub>KNN</sub>")
formula("minimise  \u03a3<sub>i</sub> (y<sub>i</sub> \u2212 \u0177<sub>i</sub>)<super>2</super> + \u03b1 \u03a3<sub>j=1..3</sub> w<sub>j</sub><super>2</super>")
terms([
    "\u0177<sub>RF</sub>, \u0177<sub>XGB</sub>, \u0177<sub>KNN</sub> = the predictions of the three models",
    "w<sub>1</sub>, w<sub>2</sub>, w<sub>3</sub> = how much Ridge trusts each model, and w<sub>0</sub> = a constant shift",
    "The first part is the error. Ridge wants it small",
    "The second part punishes big weights, so Ridge does not lean too hard on one model",
    "\u03b1 = how strong that punishment is. In code: <font name='Courier'>alpha</font>",
])
bullets([
    "We also tried adding SVR. Accuracy stayed about the same, but prediction was up to 8 times slower, so we left it out",
])
h3("Results")
model_results([
    ["Power", "Before tuning", "0.1235", "0.0582", "0.9996"],
    ["Power", "After tuning", "0.1070", "0.0392", "0.9998"],
    ["Power", "Test (final check)", "0.1118", "0.0396", "0.9997"],
    ["Rate", "Before tuning", "0.0235", "0.0047", "0.9980"],
    ["Rate", "After tuning", "0.0224", "0.0044", "0.9981"],
    ["Rate", "Test (final check)", "0.0235", "0.0055", "0.9978"],
])
h3("What tuning changed")
settings([
    ["alpha", "Power", "1", "100", "A strong penalty, because the three models give very similar power predictions and Ridge needs to keep their weights balanced"],
    ["alpha", "Rate", "1", "10", "A medium penalty was enough for rate"],
    ["with_svr", "Both", "-", "no", "SVR added training time and prediction time without making the stack more accurate"],
])
takeaway("Stacking is the most accurate on rate, but it is the slowest to train because it trains three models inside it.")
fig("main/main_05_stacking_01.png", "Stacking after tuning: predicted vs actual.")
story.append(PageBreak())

# ---------------------------------------------------------------- main comparison
h2("3.6 All five models compared (test set)")
table([
    ["Target", "Model", "MAE", "MSE", "R²", "Prediction per row (ms)"],
    ["Power", "Random Forest", "0.1097", "0.0555", "0.9996", "0.058"],
    ["Power", "Stacking", "0.1118", "0.0396", "0.9997", "0.293"],
    ["Power", "XGBoost", "0.1211", "0.0499", "0.9997", "0.006"],
    ["Power", "SVR", "0.3556", "0.6872", "0.9955", "0.644"],
    ["Power", "KNN", "0.4866", "0.8118", "0.9947", "0.047"],
    ["Rate", "Stacking", "0.0235", "0.0055", "0.9978", "0.332"],
    ["Rate", "Random Forest", "0.0261", "0.0073", "0.9971", "0.053"],
    ["Rate", "XGBoost", "0.0264", "0.0069", "0.9973", "0.002"],
    ["Rate", "SVR", "0.0540", "0.0509", "0.9800", "0.238"],
    ["Rate", "KNN", "0.0777", "0.0530", "0.9792", "0.023"],
], widths=[1.8 * cm, 3.2 * cm, 2 * cm, 2 * cm, 2 * cm, 4 * cm])
h3("Overall ranking")
table([
    ["Rank", "Model", "Accuracy (power)", "Speed (power)", "Accuracy (rate)", "Speed (rate)", "Average place"],
    ["1", "XGBoost", "3", "1", "3", "1", "2.00"],
    ["2", "Random Forest", "1", "3", "2", "3", "2.25"],
    ["3", "Stacking", "2", "4", "1", "5", "3.00"],
    ["4", "KNN", "5", "2", "5", "2", "3.50"],
    ["5", "SVR", "4", "5", "4", "4", "4.25"],
], bold_rows=(1,))
bullets([
    "<b>Most accurate:</b> Random Forest for power, Stacking for rate",
    "<b>Fastest:</b> XGBoost, about 0.006 ms per row. That is 10 times faster than Random Forest",
    "<b>Best overall: XGBoost</b>",
    ["Its errors are almost the same as the most accurate models (power MAE 0.121 vs 0.110)",
     "It is by far the fastest to predict",
     "So it gives the best balance for real-time use"],
])
fig("main/main_06_final_comparison_01.png", "Error, training time and prediction time for all five models.")
fig("main/main_06_final_comparison_02.png", "Accuracy vs speed. The best models sit in the bottom left: low error and fast. XGBoost is the furthest left.")
takeaway("in the main project every model does well (R² of 0.979 or more). XGBoost is the best all-rounder.")
story.append(PageBreak())

# ---------------------------------------------------------------- 4. scenarios
h1("4. Why we made scenarios")
p("In this step we explain why we went beyond the main brief.")
bullets([
    "In the main project all the models scored very high. It was hard to tell them apart",
    "Real 6G networks will not be one tower. They will mix towers with drones and satellites, so users are never out of coverage",
    "Real users also move. A model that works on random snapshots might not keep up with a moving user",
    "So we built two scenarios to test the models in harder, more realistic cases:",
    ["<b>Hybrid:</b> a network with a tower, a drone and a satellite",
     "<b>Real-time bus:</b> one user travels on a bus through all three, and we predict step by step"],
    "This is extra work beyond the brief. The main project stays as it is",
])
story.append(PageBreak())

# ---------------------------------------------------------------- 5. hybrid
h1("5. Scenario 1: the hybrid network")
p("In this step we explain the hybrid dataset and how the models did on it.")
h2("The dataset")
bullets([
    "The line is now longer: positions 1 to 50",
    "Three transmitters, each with its own power limit:",
])
table([
    ["Transmitter", "Where it is", "Power limit", "Best for"],
    ["Tower", "At the start of the line", "40 W", "Users at positions 1 to about 20"],
    ["Drone", "Above position 30, height 10", "30 W", "Users at about 20 to 46.5"],
    ["Satellite", "High above the whole area", "30 W", "Users at about 46.5 to 50, the backup"],
], widths=[2.5 * cm, 5 * cm, 2.3 * cm, 7.2 * cm])
bullets([
    "Each user connects to the transmitter with the lowest path loss (the serving platform)",
    "Two users on the same transmitter share it with NOMA, using its full power limit",
    "A user alone on a transmitter gets 30% to 100% of its limit, more when it is further away",
    "A transmitter with no users uses no power",
    "10,000 rows, the same 8 inputs, but now 5 outputs: the power of the tower, the drone and the satellite, and each user's rate",
])
h3("How the values vary")
table([
    ["Column", "Min", "Max", "Average", "What it means"],
    ["Position", "1", "50", "25.4", "Users spread along the longer line"],
    ["Path loss (dB)", "66", "120", "110", "Lower than the main project, because the drone and satellite help far users"],
    ["Tower power (W)", "0", "40", "21.2", "0 when nobody is on the tower"],
    ["Drone power (W)", "0", "30", "16.2", "The drone is used most"],
    ["Satellite power (W)", "0", "30", "2.8", "Mostly 0. The satellite is only used at the far end"],
    ["Ergodic rate", "0.57", "17.4", "3.4", "Higher than the main project, since users alone on a transmitter get no interference"],
], widths=[3.3 * cm, 1.4 * cm, 1.4 * cm, 1.8 * cm, 9.1 * cm])
bullets([
    "Users on each transmitter: drone about 54%, tower about 38%, satellite about 7%",
])
h2("Why this is harder for the models")
bullets([
    "The model is never told which transmitter serves each user. It has to work this out from the inputs",
    "When a user crosses from the tower's area to the drone's, the power jumps suddenly",
    "Models that make smooth guesses (KNN, SVR) struggle with these jumps",
    "Tree models (Random Forest, XGBoost) split the data into areas, so they handle jumps much better",
])

h2("Results before and after tuning (validation)")
table([
    ["Model", "Target", "MAE before", "MAE after", "R² before", "R² after", "MAE change"],
    ["Random Forest", "Power", "0.5647", "0.5575", "0.9370", "0.9368", "-1.3%"],
    ["Random Forest", "Rate", "0.0960", "0.0955", "0.9941", "0.9940", "-0.5%"],
    ["XGBoost", "Power", "0.5196", "0.4614", "0.9440", "0.9433", "-11.2%"],
    ["XGBoost", "Rate", "0.1424", "0.1211", "0.9886", "0.9923", "-14.9%"],
    ["SVR", "Power", "4.6686", "2.8917", "0.4368", "0.7775", "-38.1%"],
    ["SVR", "Rate", "0.3885", "0.3085", "0.9457", "0.9654", "-20.6%"],
    ["KNN", "Power", "3.0705", "2.3709", "0.6861", "0.5747", "-22.8%"],
    ["KNN", "Rate", "0.3141", "0.2739", "0.9694", "0.9755", "-12.8%"],
    ["Stacking", "Power", "0.4057", "0.3921", "0.9594", "0.9589", "-3.3%"],
    ["Stacking", "Rate", "0.0975", "0.0990", "0.9925", "0.9927", "+1.5%"],
], widths=[2.8 * cm, 1.5 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm])
h3("What tuning changed")
table([
    ["Model", "Setting", "Power: before → after", "Rate: before → after"],
    ["Random Forest", "trees / max_depth", "100 → 400 / no limit", "100 → 400 / no limit → 20"],
    ["XGBoost", "trees / learning_rate / depth", "100 → 500 / 0.3 → 0.05 / 6 → 7", "100 → 500 / 0.3 → 0.05 / 6 → 7, subsample 1.0 → 0.8"],
    ["SVR", "C / epsilon", "1 → 100 / 0.1 → 0.01", "1 → 100 / 0.1 → 0.01"],
    ["KNN", "k / p / weights", "5 → 1 / 2 → 1 / uniform", "5 / 2 → 1 / uniform → distance"],
    ["Stacking", "alpha", "1 → 100", "1 → 0.1"],
], widths=[2.6 * cm, 4 * cm, 4.6 * cm, 5.8 * cm])
bullets([
    "KNN picked k = 1 for power: it copies the single closest row. This lowered MAE but raised MSE (36.7 → 49.0), because when it picks the wrong transmitter the miss is large",
    "Stacking picked a low alpha of 0.1 for rate: the models disagree more here, so Ridge needs more freedom to weight them",
])
takeaway("tuning helped the weak models most (SVR, KNN). The tree models were already close to their best.")

h2("All five models compared (test set)")
table([
    ["Target", "Model", "MAE", "MSE", "R²", "Prediction per row (ms)"],
    ["Power", "Stacking", "0.3917", "3.4306", "0.9560", "0.110"],
    ["Power", "XGBoost", "0.4332", "4.5642", "0.9437", "0.004"],
    ["Power", "Random Forest", "0.5727", "5.1619", "0.9323", "0.027"],
    ["Power", "KNN", "2.5456", "52.9921", "0.5307", "0.011"],
    ["Power", "SVR", "2.8668", "27.7851", "0.7777", "0.451"],
    ["Rate", "Random Forest", "0.1098", "0.0852", "0.9916", "0.026"],
    ["Rate", "Stacking", "0.1135", "0.1192", "0.9882", "0.094"],
    ["Rate", "XGBoost", "0.1340", "0.1346", "0.9867", "0.002"],
    ["Rate", "KNN", "0.2872", "0.2731", "0.9730", "0.021"],
    ["Rate", "SVR", "0.3338", "0.3543", "0.9649", "0.281"],
], widths=[1.8 * cm, 3.2 * cm, 2 * cm, 2 * cm, 2 * cm, 4 * cm])
h3("Overall ranking")
table([
    ["Rank", "Model", "Accuracy (power)", "Speed (power)", "Accuracy (rate)", "Speed (rate)", "Average place"],
    ["1", "XGBoost", "2", "1", "3", "1", "1.75"],
    ["2", "Random Forest", "3", "3", "1", "3", "2.50"],
    ["3", "Stacking", "1", "4", "2", "4", "2.75"],
    ["4", "KNN", "4", "2", "4", "2", "3.00"],
    ["5", "SVR", "5", "5", "5", "5", "5.00"],
], bold_rows=(1,))
h2("Best model: XGBoost, and why")
bullets([
    "It is second most accurate on power (R² 0.944), close behind Stacking (0.956)",
    "It is the fastest by far: 0.004 ms per row, about 30 times faster than Stacking",
    "Stacking is a little more accurate, but it is slower and takes 30 s to train",
    "KNN and SVR fall apart on power (R² 0.53 and 0.78), because they blur the jump between transmitters",
])
h2("Telling the model the serving platform")
bullets([
    "We added the serving platform of each user as 2 extra inputs (10 inputs instead of 8)",
    "We tried this on the best two models",
])
table([
    ["Model", "Target", "8 inputs: MAE / R²", "10 inputs: MAE / R²", "MAE change"],
    ["XGBoost", "Power", "0.4614 / 0.9433", "0.0252 / 0.9999", "-94.5%"],
    ["XGBoost", "Rate", "0.1211 / 0.9923", "0.1050 / 0.9933", "-13.3%"],
    ["Random Forest", "Power", "0.5575 / 0.9368", "0.0778 / 0.9989", "-86.1%"],
    ["Random Forest", "Rate", "0.0955 / 0.9940", "0.0846 / 0.9945", "-11.5%"],
], widths=[3 * cm, 1.8 * cm, 4 * cm, 4 * cm, 2.6 * cm])
bullets([
    "Power error almost disappears once the model knows which transmitter serves each user",
    "So nearly all of the power error came from guessing the transmitter wrong",
    "In a real network the serving platform is known, so it is worth giving it to the model",
])
takeaway("in the hybrid network XGBoost is the best overall. Giving the model the serving platform cuts its power error by 94.5%.")

h2("Plots")
fig("hybrid/hybrid_06_final_comparison_01.png", "All five models: error, training time and prediction time.")
fig("hybrid/hybrid_06_final_comparison_02.png", "Accuracy vs speed. XGBoost is low error and the furthest left (fastest). KNN and SVR are high error on power.")
fig("hybrid/hybrid_01_random_forest_01.png", "Random Forest before tuning: predicted vs actual.")
fig("hybrid/hybrid_01_random_forest_02.png", "Random Forest after tuning. The tower power is near perfect. The drone and satellite power have more spread, near the switch points.")
fig("hybrid/hybrid_01_random_forest_03.png", "Which inputs the forest relies on.")
fig("hybrid/hybrid_01_random_forest_04.png", "Random Forest: every setting tried, error against training time.")
fig("hybrid/hybrid_02_xgboost_01.png", "XGBoost before tuning: predicted vs actual.")
fig("hybrid/hybrid_02_xgboost_02.png", "XGBoost: error and training time, before and after tuning.")
fig("hybrid/hybrid_02_xgboost_03.png", "XGBoost after tuning: predicted vs actual.")
fig("hybrid/hybrid_03_svr_01.png", "SVR before tuning. The power points spread far from the line.")
fig("hybrid/hybrid_03_svr_02.png", "SVR after tuning. Better, but power is still spread out.")
fig("hybrid/hybrid_03_svr_03.png", "SVR extra: error and training time as C grows.")
fig("hybrid/hybrid_03_svr_04.png", "SVR extra: the tuned setting vs the best larger-C setting.")
fig("hybrid/hybrid_04_knn_01.png", "KNN before tuning: predicted vs actual.")
fig("hybrid/hybrid_04_knn_02.png", "KNN after tuning. Many power points sit at 0 or at the limit when the real value is the other one: KNN picked the wrong transmitter.")
fig("hybrid/hybrid_04_knn_03.png", "KNN: every setting tried, error against time.")
fig("hybrid/hybrid_05_stacking_01.png", "Stacking after tuning: predicted vs actual.")
story.append(PageBreak())

# ---------------------------------------------------------------- 6. bus
h1("6. Scenario 2: the real-time bus journey")
p("In this step we test the models on a user who is moving, one step at a time.")
h2("The idea")
p("Let's assume a user is travelling on a bus from one city to another. As the bus moves, everything that affects "
  "the signal keeps changing. Now compare that with a person sitting at home close to the tower. Their signal is much steadier. "
  "We want to see how the models keep up with the user on the bus.")
h2("The setup")
bullets([
    "The same network and the same trained models as the hybrid scenario",
    "1000 steps. At each step the models predict the power and rate for that moment",
    "User at home (User 1): fixed at position 3, always on the tower",
    "User on the bus (User 2): goes from position 1 out to 50 and back",
    "Handover: when the bus user's connection moves to another transmitter. There are 4:",
])
table([
    ["Step", "Change", "Position"],
    ["214", "Tower to drone", "20.0"],
    ["414", "Drone to satellite", "46.5"],
    ["587", "Satellite to drone", "46.4"],
    ["787", "Drone to tower", "19.9"],
], widths=[2 * cm, 5 * cm, 3 * cm])
bullets([
    "At each handover all 5 outputs change at once, so this is the hardest moment for the models",
    "As the bus moves away from a transmitter, that transmitter needs more power to keep sending data",
])

h2("Results over the whole journey")
p("Average is the time per prediction. Within 1 ms is the share of steps answered in under 1 millisecond.")
h3("Power")
table([
    ["Model", "MAE", "MSE", "R²", "Average (ms)", "Within 1 ms"],
    ["Stacking", "0.1883", "1.3942", "0.9802", "108.4", "0%"],
    ["XGBoost", "0.1996", "1.9678", "0.9721", "0.30", "99.8%"],
    ["Random Forest", "0.3589", "1.8907", "0.9731", "31.5", "0%"],
    ["KNN", "2.0734", "35.1595", "0.5049", "0.27", "99.9%"],
    ["SVR", "2.2146", "18.8511", "0.7328", "1.23", "0%"],
], widths=[3.2 * cm, 2 * cm, 2 * cm, 2 * cm, 3 * cm, 2.6 * cm])
h3("Rate")
table([
    ["Model", "MAE", "MSE", "R²", "Average (ms)", "Within 1 ms"],
    ["Random Forest", "0.2658", "0.7581", "0.9388", "31.4", "0%"],
    ["Stacking", "0.2743", "0.8686", "0.9334", "75.0", "0%"],
    ["XGBoost", "0.2967", "1.0301", "0.9178", "0.25", "99.9%"],
    ["KNN", "0.5385", "1.6549", "0.8656", "0.43", "99.8%"],
    ["SVR", "0.7151", "2.5104", "0.8055", "0.81", "98.6%"],
], widths=[3.2 * cm, 2 * cm, 2 * cm, 2 * cm, 3 * cm, 2.6 * cm])
h3("Power error in each part of the journey (MAE)")
table([
    ["Model", "On tower", "On drone", "On satellite", "Near handovers"],
    ["Stacking", "0.044", "0.088", "0.147", "1.389"],
    ["XGBoost", "0.008", "0.100", "0.259", "1.442"],
    ["Random Forest", "0.000", "0.142", "0.794", "2.233"],
    ["KNN", "0.372", "1.734", "4.771", "6.864"],
    ["SVR", "0.992", "0.900", "6.395", "6.160"],
], widths=[3.2 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 3 * cm])
bullets([
    "Every model makes its biggest errors near handovers, when everything changes at once",
    "Near handovers means 10 steps either side of a switch",
])

h2("Best model for live use: XGBoost, and why")
bullets([
    "It is ranked 1st overall over the journey",
    "Its power error is almost as low as Stacking's (MAE 0.200 vs 0.188)",
    "It answers in about 0.3 ms per step, and in under 1 ms for 99.8% of steps",
    "Stacking is about 300 times slower, around 75 to 108 ms per step. That is too slow to keep up live",
    "Random Forest is accurate on rate but needs about 31 ms per step",
    "KNN is fast but flickers near handovers. SVR is too smooth and lags behind the changes",
    "So XGBoost tells the network how much power to send, quickly enough to act on it before the bus moves on",
])

h2("How the journey graph works")
p("Let's assume a user is on a bus going from one city to another, and another person is sitting at home close to the tower.")
h3("What the graph shows")
bullets([
    "The bottom axis is time: steps 0 to 1000 of the journey",
    "There is one panel for each thing we predict:",
    ["the tower's power", "the drone's power", "the satellite's power", "the bus user's data rate"],
])
h3("The black line")
bullets([
    "It shows the actual power each transmitter needs to send at each step, so the user gets a good signal",
    "It's the correct answer, worked out from the full calculation",
])
h3("The model lines over the black line")
bullets([
    "Each coloured line is one model",
    "At every step, the model tries to predict the best power output for the user, without doing the full calculation",
    "The closer a model's line sits to the black line, the better it is at predicting the right power",
    "If a model's line is above the black line, it would send too much power, which wastes it",
    "If it's below, it would send too little, so the user's signal drops",
])
h3("The journey, step by step")
bullets([
    "<b>Start:</b> the bus is on the tower. It shares the tower with the home user, so the tower uses its full power",
    "<b>Bus moves onto the drone:</b>",
    ["The tower's power drops, because it only serves the home user now",
     "The drone's power goes up, because it picks up the bus user"],
    "<b>On the drone:</b>",
    ["As the bus moves closer to the drone, the drone needs less power",
     "As the bus moves away from the drone, it needs more power to keep sending data"],
    "<b>Bus moves onto the satellite:</b> the drone's power drops to 0 and the satellite takes over. The bus is far away, so the data rate is low",
    "<b>The way back:</b> the same thing happens in reverse, from the satellite to the drone, then back to the tower",
])
h3("How each model handles this")
bullets([
    "<b>XGBoost, Random Forest and Stacking:</b> their lines stay on the black line, even when the bus switches transmitter",
    "<b>KNN:</b> its line jumps around near the switches, because it isn't sure which transmitter the bus is on",
    "<b>SVR:</b> its line moves too slowly, so it lags behind when the power jumps",
])
h3("To recap")
bullets([
    "The black line is the power the user actually needs",
    "The model lines are each model's prediction of that best power",
    "The best model is the one whose line stays closest to the black line and is fast enough to keep up",
    "That's XGBoost. It's about as accurate as Stacking, but it answers in about 0.3 ms per step, while Stacking takes about 100 ms",
])

h2("Plots")
fig("realtime_bus/realtime_bus_01_realtime_demo_01.png",
    "True vs predicted over the journey. The black line is the real value. Models that stay on the black line are predicting the right power and rate at each moment.",
    max_h=16 * cm)
fig("realtime_bus/realtime_bus_01_realtime_demo_02.png",
    "The same, one model at a time. XGBoost, Random Forest and Stacking follow the black line. KNN jumps near handovers. SVR ramps slowly and lags.",
    max_h=20 * cm)
fig("realtime_bus/realtime_bus_01_realtime_demo_03.png",
    "Prediction time per step. XGBoost and KNN stay far below 1 ms. Random Forest and Stacking take tens of milliseconds.")
takeaway("for a moving user XGBoost is the best choice: accurate enough and fast enough to keep up step by step.")
story.append(PageBreak())

# ---------------------------------------------------------------- 7. conclusion
h1("7. Overall conclusion")
p("In this step we bring together what we found across the whole project.")
table([
    ["", "Main project", "Hybrid network", "Bus journey"],
    ["Most accurate (power)", "Random Forest", "Stacking", "Stacking"],
    ["Most accurate (rate)", "Stacking", "Random Forest", "Random Forest"],
    ["Fastest", "XGBoost", "XGBoost", "XGBoost"],
    ["Best overall", "XGBoost", "XGBoost", "XGBoost"],
], widths=[4 * cm, 4.3 * cm, 4.3 * cm, 4.3 * cm], bold_rows=(4,))
bullets([
    "<b>Machine learning can replace the heavy maths.</b> The best models predict power and rate with R² above 0.99 in the main project, in a fraction of a millisecond",
    "<b>XGBoost is the best overall in every case.</b> It is never far behind the most accurate model, and it is always the fastest",
    "<b>Tree models win.</b> Random Forest, XGBoost and Stacking (built on them) handle the sudden jumps in power. KNN and SVR blur them",
    "<b>Tuning helps the weak models most.</b> SVR's power error dropped by 64% in the main project. Random Forest barely changed",
    "<b>The harder the network, the bigger the gap between models.</b> In the main project all five did well. In the hybrid network KNN and SVR fell apart on power",
    "<b>Knowing the serving platform matters.</b> Adding it as an input cut XGBoost's power error by 94.5%",
    "<b>Speed matters for moving users.</b> Stacking is accurate, but at 75 to 108 ms per step it cannot keep up live. XGBoost at about 0.3 ms can",
])
takeaway("XGBoost gives the best balance of accuracy and speed, which makes it the right choice for real-time 6G power allocation.")


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{doc.page}")
    canvas.restoreState()


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                  topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                  title="6G NOMA ML prediction: project journey").build(
    story, onFirstPage=footer, onLaterPages=footer)
print("Saved", OUT)
