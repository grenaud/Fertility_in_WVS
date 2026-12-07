#!/usr/bin/env python
# coding: utf-8
"""
Fertility-in-WVS : which VALUE questions best predict Number of children (Q274)?

This is a *quick study* that reuses the exact question set from the clustering
project in ../WVS :
  - the same value-question catalogue (dict_questions, Q1..Q259), and
  - the same list of "circumstantial" questions that were removed (cols_to_remove).

Both are read directly out of ../WVS/WVS.py so there is a single source of truth
and we are guaranteed to "retain only the same questions". Nothing in ../WVS is
modified; all outputs are written into this directory.

Target variable
---------------
Q274 "How many children do you have" (0 = none ... 8+). Negative values are
missing codes (-1 dk, -2 no answer, -4 not asked, -5 missing) and are set to NaN.

Method
------
We restrict to respondents aged > 45 (Q262), i.e. people who have essentially
*completed* their fertility. This removes the age confound structurally (an
older sample with near-final child counts) so we do NOT partial out age.

For every retained value question we compute its association with Q274 using
Spearman rank correlation (robust to the ordinal, non-normal scales and to the
different scale lengths across questions).

Because pooling respondents worldwide would let cross-country differences
masquerade as an individual-level relationship (ecological fallacy), we report
two numbers:

  r_within      : mean *within-country* Spearman corr, averaged over countries
                  via Fisher-z (n-weighted). -> the worldwide individual-level
                  signal, purged of between-country composition.
  r_pooled      : naive global pooled Spearman, for reference/contrast.

We then rank predictors, and for the top predictors show the per-country
correlation so we can see *where* values track fertility most strongly.
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.gridspec import GridSpec
from matplotlib.colors import to_hex
from scipy import stats
from scipy.cluster.hierarchy import linkage, dendrogram

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["DejaVu Serif"]

WVS_DIR   = "WVS/"#to set 
DATA_FILE = os.path.join(WVS_DIR, "WVS_Cross-National_Wave_7_csv_v6_0.csv.gz")
SRC_FILE  = os.path.join(WVS_DIR, "WVS.py")
OUT_DIR   = "Fertility_in_WVS/" #to set

TARGET      = "Q274"   # Number of children
AGE_COL     = "Q262"   # Age
SEX_COL     = "Q260"   # Sex
COUNTRY_RAW = "B_COUNTRY_ALPHA"

AGE_MIN       = 45     # keep respondents strictly older than this ("completed" fertility)
MIN_N_COUNTRY = 150    # min respondents in a country to use its within-country corr
MIN_N_PAIR    = 80     # min non-missing pairs for a (question,country) corr
TOP_N         = 25     # how many top predictors to visualise


# ---------------------------------------------------------------------------
# 1. Pull the SAME question set out of ../WVS/WVS.py (single source of truth)
# ---------------------------------------------------------------------------
def load_question_definitions(src_file):
    """Extract dict_questions and cols_to_remove verbatim from WVS.py."""
    src_lines = open(src_file).read().split("\n")
    src_lines = [l.replace("Semetic", "Semitic") for l in src_lines]  # fix typo
    src = "\n".join(src_lines)

    # cols_to_remove is a single (long) statement terminated by ';'
    m = re.search(r"cols_to_remove\s*=\s*(\[.*?\])\s*;", src, re.S)
    ns = {}
    exec("cols_to_remove = " + m.group(1), ns)

    # dict_questions spans a known, self-contained block; grab from its start
    # line to the first line that is exactly '}' at column 0 or indented once.
    start = next(i for i, l in enumerate(src_lines)
                 if l.startswith("dict_questions"))
    end = next(i for i in range(start + 1, len(src_lines))
               if re.match(r"^\s*\}\s*$", src_lines[i]))
    block = "\n".join(src_lines[start:end + 1])
    exec(block, ns)

    # dict_countrycode2info : code -> [.., full name, .., group, ..]; ends with '};'
    cstart = next(i for i, l in enumerate(src_lines)
                  if l.startswith("dict_countrycode2info"))
    cend = next(i for i in range(cstart + 1, len(src_lines))
                if re.match(r"^\s*\}\s*;?\s*$", src_lines[i]))
    cblock = "\n".join(src_lines[cstart:cend + 1]).rstrip().rstrip(";")
    exec(cblock, ns)
    names = {k: v[1].replace("_", " ") for k, v in ns["dict_countrycode2info"].items()}
    groups = {k: v[3] for k, v in ns["dict_countrycode2info"].items()}

    # dict_langfam2color : group -> RGB tuple
    lstart = next(i for i, l in enumerate(src_lines)
                  if l.startswith("dict_langfam2color"))
    lend = next(i for i in range(lstart + 1, len(src_lines))
                if re.match(r"^\s*\}\s*$", src_lines[i]))
    exec("\n".join(src_lines[lstart:lend + 1]), ns)
    famcolors = dict(ns["dict_langfam2color"])

    return (ns["dict_questions"], list(dict.fromkeys(ns["cols_to_remove"])),
            names, groups, famcolors)


dict_questions, cols_to_remove, country_names, country_groups_map, fam_colors = \
    load_question_definitions(SRC_FILE)

# Retained value questions = catalogued value questions MINUS circumstantial ones
retained_questions = [q for q in dict_questions if q not in set(cols_to_remove)]
print(f"Catalogued value questions : {len(dict_questions)}")
print(f"Circumstantial (removed)   : {len(set(cols_to_remove) & set(dict_questions))}")
print(f"Retained value questions   : {len(retained_questions)}")


# ---------------------------------------------------------------------------
# 2. Load only the columns we need
# ---------------------------------------------------------------------------
header = pd.read_csv(DATA_FILE, compression="gzip", nrows=0).columns.tolist()
retained_in_data = [q for q in retained_questions if q in header]
usecols = [COUNTRY_RAW, TARGET, AGE_COL, SEX_COL] + retained_in_data
print(f"Retained questions present in data : {len(retained_in_data)}")

df = pd.read_csv(DATA_FILE, compression="gzip", usecols=usecols, encoding="utf8")
df = df.rename(columns={COUNTRY_RAW: "COUNTRIES"})

# Missing codes -> NaN (all WVS missing codes are negative)
for c in [TARGET, AGE_COL] + retained_in_data:
    df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[df[c] < 0, c] = np.nan

# Drop questions that survived the catalogue but were essentially not asked
# (mirrors the >80% "not asked" filter in the original pipeline).
valid_frac = df[retained_in_data].notna().mean()
kept = valid_frac[valid_frac > 0.2].index.tolist()
dropped_sparse = sorted(set(retained_in_data) - set(kept))
if dropped_sparse:
    print(f"Dropped {len(dropped_sparse)} near-empty questions: {dropped_sparse}")
retained_in_data = kept

df = df.dropna(subset=[TARGET])
print(f"Respondents with a valid Number-of-children answer : {len(df):,}")

# Restrict to "completed fertility": respondents older than AGE_MIN.
before = len(df)
df = df[df[AGE_COL] > AGE_MIN]
print(f"After restricting to age > {AGE_MIN} : {len(df):,} "
      f"({len(df)/before:.0%} of respondents kept)")
print(f"Countries : {df['COUNTRIES'].nunique()}")


# ---------------------------------------------------------------------------
# 3. Correlation helpers
# ---------------------------------------------------------------------------
def spearman(x, y):
    m = x.notna() & y.notna()
    if m.sum() < MIN_N_PAIR:
        return np.nan, int(m.sum())
    if x[m].nunique() < 2 or y[m].nunique() < 2:
        return np.nan, int(m.sum())
    r, _ = stats.spearmanr(x[m], y[m])
    return r, int(m.sum())


def fisher_mean(rs, ns):
    """n-weighted average correlation via Fisher z-transform."""
    rs = np.asarray(rs, float); ns = np.asarray(ns, float)
    ok = np.isfinite(rs) & (ns > 3)
    if ok.sum() == 0:
        return np.nan, 0
    rs, ns = np.clip(rs[ok], -0.999, 0.999), ns[ok]
    z = np.arctanh(rs)
    w = ns - 3
    zbar = np.sum(w * z) / np.sum(w)
    return np.tanh(zbar), int(ok.sum())


# ---------------------------------------------------------------------------
# 4. Per-question worldwide association
# ---------------------------------------------------------------------------
countries = sorted(df["COUNTRIES"].unique())
country_groups = {c: g for c, g in df.groupby("COUNTRIES")
                  if g[TARGET].notna().sum() >= MIN_N_COUNTRY}
print(f"Countries usable (>= {MIN_N_COUNTRY} answers) : {len(country_groups)}")

# Matrix of per-country raw correlations (question x country) for later inspection
percountry_r = pd.DataFrame(index=retained_in_data,
                            columns=list(country_groups.keys()), dtype=float)
percountry_n = pd.DataFrame(index=retained_in_data,
                            columns=list(country_groups.keys()), dtype=float)

rows = []
for q in retained_in_data:
    # pooled
    r_pool, n_pool = spearman(df[q], df[TARGET])

    rs, ns = [], []
    for c, g in country_groups.items():
        r, n = spearman(g[q], g[TARGET])
        percountry_r.loc[q, c] = r
        percountry_n.loc[q, c] = n
        rs.append(r); ns.append(n)

    r_within, k_within = fisher_mean(rs, ns)

    rows.append({
        "question": q,
        "text": dict_questions[q]["question"],
        "category": dict_questions[q]["category"],
        "r_within": r_within,
        "r_pooled": r_pool,
        "n_countries": k_within,
        "n_pooled": n_pool,
    })

res = pd.DataFrame(rows)
res["abs_within"] = res["r_within"].abs()
res = res.sort_values("abs_within", ascending=False).reset_index(drop=True)

# ---------------------------------------------------------------------------
# 4b. Political polarity of each question (from the WVS-7 codebook)
# ---------------------------------------------------------------------------
# For each politically-valenced question we record:
#   orient : +1 if a HIGH raw value is the CONSERVATIVE pole,
#            -1 if a HIGH raw value is the LIBERAL/progressive pole.
#   con    : short phrase naming the CONSERVATIVE pole (for the plot label).
# The signed "conservative correlation" is then orient * r_within, so that a
# POSITIVE value means "the conservative position goes with MORE children".
# Questions without a clear left-right pole are left out (treated as neutral).
#
# Scale directions verified against the WVS-7 master codebook:
#  - "Justifiable" battery (1=never .. 10=always): HIGH = permissive/liberal.
#  - "Important in life" (1=very .. 4=not at all): HIGH = not important/secular.
#  - Importance of God (1=not at all .. 10=very): HIGH = religious/conservative.
#  - Agree/disagree items (1=agree strongly .. 5/4=disagree strongly).
POLARITY = {
    # --- Religion (secular pole = liberal) ---
    "Q6":    (-1, "Religion very important"),
    "Q164":  (+1, "God very important"),
    "Q165":  (-1, "Believes in God"),            # 1=yes,2=no -> high=no=liberal
    "Q169":  (-1, "Religion right over science"),# 1=agree -> low=conservative
    "Q170":  (-1, "Only my religion acceptable"),
    "Q171":  (-1, "Attends services often"),     # 1=weekly -> low=conservative
    "Q172":  (-1, "Prays often"),
    "Q172R": (-1, "Prays often"),
    "Q173":  (-1, "A religious person"),         # 1=religious -> low=conservative
    "Q64":   (-1, "Trusts the churches"),        # 1=great deal -> low=conservative
    "Q94":   (+1, "Active church member"),       # 2=active -> high=conservative
    # --- Traditional / sexual morality (permissive pole = liberal) ---
    "Q1":    (-1, "Family very important"),
    "Q37":   (-1, "Duty to have children (agree)"),
    "Q182":  (-1, "Homosexuality not justifiable"),
    "Q183":  (-1, "Prostitution not justifiable"),
    "Q184":  (-1, "Abortion not justifiable"),
    "Q185":  (-1, "Divorce not justifiable"),
    "Q186":  (-1, "Sex before marriage not justif."),
    "Q187":  (-1, "Suicide not justifiable"),
    "Q188":  (-1, "Euthanasia not justifiable"),
    "Q193":  (-1, "Casual sex not justifiable"),
    "Q36":   (+1, "Gay couples NOT good parents"),  # 5=disagree -> high=conservative
    # --- Gender roles (egalitarian pole = liberal) ---
    "Q33":   (-1, "Men more right to jobs (agree)"),
    # --- Authority (pro-authority = conservative) ---
    "Q45":   (-1, "Wants more respect for authority"),
}

res["orient"] = res["question"].map(lambda q: POLARITY[q][0] if q in POLARITY else np.nan)
res["con_pole"] = res["question"].map(lambda q: POLARITY[q][1] if q in POLARITY else "")
# Positive => conservative pole associated with MORE children.
res["r_conservative"] = res["orient"] * res["r_within"]
res["is_political"] = res["question"].isin(POLARITY)

res.drop(columns=["abs_within"]).to_csv(
    os.path.join(OUT_DIR, "fertility_predictors_worldwide.csv"), index=False)
percountry_r.to_csv(os.path.join(OUT_DIR, "fertility_percountry_corr.csv"))

pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 55)
print("\n=== TOP 25 worldwide predictors of Number of children, age > "
      f"{AGE_MIN} (by within-country Spearman) ===")
print(res.head(25)[["question", "text", "category",
                     "r_within", "r_pooled", "n_countries"]].to_string(index=False))


# ---------------------------------------------------------------------------
# 5. Where does the relationship hold most strongly?
#    For the top-N worldwide predictors, how strongly do they track fertility
#    in each country (mean |r| over those predictors)?
# ---------------------------------------------------------------------------
top_q = res.head(TOP_N)["question"].tolist()
country_strength = percountry_r.loc[top_q].abs().mean(axis=0).sort_values(ascending=False)
country_strength = country_strength.rename("mean_abs_r_top_predictors")
country_strength.to_csv(os.path.join(OUT_DIR, "fertility_country_strength.csv"))

print(f"\n=== Countries where the top-{TOP_N} value predictors track fertility "
      "MOST strongly (mean |Spearman|) ===")
print(country_strength.head(15).round(3).to_string())
print(f"\n=== ... and where they track fertility LEAST ===")
print(country_strength.tail(10).round(3).to_string())


# ---------------------------------------------------------------------------
# 6. Figures
# ---------------------------------------------------------------------------
# 6a. Top predictors, POLARIZED onto a liberal <-> conservative axis, styled
#     as a magazine ("Economist"-style) chart. Every top predictor turns out to
#     sit on the conservative side, so all bars point one way; the liberal pole
#     of the same axis is captioned at the top, the conservative pole at bottom.
#
# Full-sentence stance labels (the answer given by people with MORE children).
MAG_LABEL = {
    "Q37":  "Having children is a duty to society",
    "Q186": "Sex before marriage is never justifiable",
    "Q193": "Casual sex is never justifiable",
    "Q1":   "Family is very important in life",
    "Q164": "God is very important in one's life",
    "Q170": "The only acceptable religion is my own",
    "Q172": "Prays frequently",
    "Q184": "Abortion is never justifiable",
    "Q182": "Homosexuality is never justifiable",
    "Q183": "Prostitution is never justifiable",
    "Q171": "Attends religious services frequently",
    "Q169": "When science and religion conflict, religion is right",
    "Q6":   "Religion is very important in life",
    "Q185": "Divorce is never justifiable",
    "Q64":  "Has confidence in the churches",
    "Q33":  "When jobs are scarce, men have more right to a job",
    "Q173": "Considers oneself a religious person",
    "Q187": "Suicide is never justifiable",
    "Q36":  "Same-sex couples are not as good parents",
    "Q188": "Euthanasia is never justifiable",
    "Q94":  "Is an active member of a church",
    "Q165": "Believes in God",
    "Q45":  "Wants greater respect for authority",
}

# ---------------------------------------------------------------------------
# Translations : every figure is rendered in English (*.png) and French (*_fr.png)
# ---------------------------------------------------------------------------
LANGS = ["en", "fr"]

MAG_LABEL_FR = {
    "Q37":  "Avoir des enfants est un devoir envers la société",
    "Q186": "Les rapports avant le mariage ne sont jamais justifiables",
    "Q193": "Les rapports sans lendemain ne sont jamais justifiables",
    "Q1":   "La famille est très importante dans la vie",
    "Q164": "Dieu est très important dans la vie",
    "Q170": "La seule religion acceptable est la mienne",
    "Q172": "Prie fréquemment",
    "Q184": "L'avortement n'est jamais justifiable",
    "Q182": "L'homosexualité n'est jamais justifiable",
    "Q183": "La prostitution n'est jamais justifiable",
    "Q171": "Assiste fréquemment aux offices religieux",
    "Q169": "En cas de conflit science-religion, la religion a raison",
    "Q6":   "La religion est très importante dans la vie",
    "Q185": "Le divorce n'est jamais justifiable",
    "Q64":  "A confiance dans les Églises",
    "Q33":  "Emploi rare : les hommes y ont plus droit que les femmes",
    "Q173": "Se considère comme une personne religieuse",
    "Q187": "Le suicide n'est jamais justifiable",
    "Q36":  "Les couples de même sexe ne sont pas d'aussi bons parents",
    "Q188": "L'euthanasie n'est jamais justifiable",
    "Q94":  "Est membre actif d'une Église",
    "Q165": "Croit en Dieu",
    "Q45":  "Souhaite un plus grand respect de l'autorité",
}

# full neutral question wording (heatmap rows), French
QTEXT_FR = {
    "Q41":   "Le travail doit toujours primer, même au prix de moins de temps libre",
    "Q37":   "Devoir envers la société d'avoir des enfants",
    "Q33":   "Emploi rare : les hommes ont plus droit à un emploi que les femmes",
    "Q173":  "Personne religieuse",
    "Q171":  "Fréquence de présence aux offices religieux",
    "Q64":   "Confiance : les Églises",
    "Q6":    "Importance dans la vie : la religion",
    "Q169":  "En cas de conflit science-religion, la religion a toujours raison",
    "Q170":  "La seule religion acceptable est la mienne",
    "Q172R": "Fréquence de prière (construit)",
    "Q172":  "Fréquence de prière",
    "Q188":  "Justifiable : l'euthanasie",
    "Q184":  "Justifiable : l'avortement",
    "Q165":  "Croyance : en Dieu",
    "Q183":  "Justifiable : la prostitution",
    "Q193":  "Justifiable : les rapports sans lendemain",
    "Q187":  "Justifiable : le suicide",
    "Q182":  "Justifiable : l'homosexualité",
    "Q58":   "Confiance : votre famille",
    "Q1":    "Importance dans la vie : la famille",
    "Q185":  "Justifiable : le divorce",
    "Q186":  "Justifiable : les rapports avant le mariage",
    "Q36":   "Les couples homosexuels sont d'aussi bons parents que les autres",
    "Q164":  "Importance de Dieu",
    "Q94":   "Adhésion active/inactive : Église ou organisation religieuse",
}

CAT_FR = {"Religion": "Religion", "Morality": "Morale", "Gender": "Genre",
          "Politics": "Politique", "Economical": "Économie"}

FAM_FR = {"Anglosphere": "Anglosphère", "EastAsia": "Asie de l'Est",
          "Germanic": "Germanique", "Indo-Iranian": "Indo-iranien",
          "Other": "Autre", "Latin": "Latin", "Semitic": "Sémitique",
          "Slavic": "Slave", "SubSaharanAfrica": "Afrique subsaharienne",
          "Turkic": "Turcique", "Isolate": "Isolat"}

COUNTRY_FR = {
    "USA": "États-Unis", "MYS": "Malaisie", "CYP": "Chypre", "NZL": "Nouvelle-Zélande",
    "SVK": "Slovaquie", "TUR": "Turquie", "SGP": "Singapour", "TJK": "Tadjikistan",
    "IRN": "Iran", "KGZ": "Kirghizistan", "AND": "Andorre", "AUS": "Australie",
    "DEU": "Allemagne", "KAZ": "Kazakhstan", "HKG": "Hong Kong", "TWN": "Taïwan",
    "NLD": "Pays-Bas", "BRA": "Brésil", "CZE": "Tchéquie", "NGA": "Nigéria",
    "ROU": "Roumanie", "GRC": "Grèce", "ARM": "Arménie", "TUN": "Tunisie",
    "BOL": "Bolivie", "COL": "Colombie", "CAN": "Canada", "MEX": "Mexique",
    "RUS": "Russie", "URY": "Uruguay", "ZWE": "Zimbabwe", "THA": "Thaïlande",
    "NIC": "Nicaragua", "IRQ": "Irak", "ARG": "Argentine", "ETH": "Éthiopie",
    "MAR": "Maroc", "MAC": "Macao", "CHL": "Chili", "UKR": "Ukraine",
    "GTM": "Guatemala", "ECU": "Équateur", "JOR": "Jordanie", "EGY": "Égypte",
    "VEN": "Venezuela", "IND": "Inde", "PER": "Pérou", "MDV": "Maldives",
    "BGD": "Bangladesh", "JPN": "Japon", "PHL": "Philippines", "LBY": "Libye",
    "LBN": "Liban", "CHN": "Chine", "MMR": "Birmanie", "SRB": "Serbie",
    "UZB": "Ouzbékistan", "MNG": "Mongolie", "PAK": "Pakistan", "VNM": "Viêt Nam",
    "KOR": "Corée du Sud", "PRI": "Porto Rico", "IDN": "Indonésie",
}

def cat_name(cat, lang):
    return CAT_FR.get(cat, cat) if lang == "fr" else cat

def fam_name(fam, lang):
    return FAM_FR.get(fam, fam) if lang == "fr" else fam

def cty_name(code, lang):
    if lang == "fr":
        return COUNTRY_FR.get(code, country_names.get(code, code))
    return country_names.get(code, code)

def qtext(q, lang):
    return QTEXT_FR.get(q, dict_questions[q]["question"]) if lang == "fr" \
        else dict_questions[q]["question"]

def mag_label(q, lang):
    return MAG_LABEL_FR.get(q, MAG_LABEL[q]) if lang == "fr" else MAG_LABEL[q]

# political questions, drop the recoded duplicate Q172R, keep those we can label
pol = res[res["is_political"] & (res["question"] != "Q172R")].copy()
pol = pol[pol["question"].isin(MAG_LABEL)]
pol = pol.reindex(pol["r_within"].abs().sort_values(ascending=False).index)
pol = pol.head(TOP_N).iloc[::-1]   # strongest at the top

ECON_RED  = "#E3120B"   # The Economist red
ECON_BLUE = "#2166ac"
INK       = "#121212"
GREY      = "#5b5b5b"

# color each bar by the question's thematic category
CAT_COLORS = {
    "Religion":   "#2E5A87",   # deep blue
    "Morality":   "#E3120B",   # red
    "Gender":     "#1F9E89",   # teal
    "Politics":   "#F2A900",   # amber
    "Economical": "#8153A6",   # purple
}
bar_colors = [CAT_COLORS.get(c, GREY) for c in pol["category"]]

STR_6A = {
    "en": dict(
        title="Go forth and multiply",
        sub="Which social values predict how many children people have",
        note="World Values Survey, wave 7 (2017–22). Respondents aged over 45, so "
             "family size is essentially final.",
        lib="◀  the LIBERAL / progressive answer goes with FEWER children",
        con="the CONSERVATIVE / traditional answer goes with MORE children  ▶",
        xlab="Mean within-country Spearman correlation with number of children",
        src="Source: World Values Survey, wave 7  ·  64 countries  ·  "
            "values shown are correlations averaged within countries",
        legend="Question theme"),
    "fr": dict(
        title="Croissez et multipliez",
        sub="Quelles valeurs sociales prédisent le nombre d'enfants",
        note="World Values Survey, vague 7 (2017–22). Répondants de plus de 45 ans, "
             "dont la taille de la famille est essentiellement définitive.",
        lib="◀  la réponse LIBÉRALE / progressiste va avec MOINS d'enfants",
        con="la réponse CONSERVATRICE / traditionnelle va avec PLUS d'enfants  ▶",
        xlab="Corrélation de Spearman intra-pays moyenne avec le nombre d'enfants",
        src="Source : World Values Survey, vague 7  ·  64 pays  ·  "
            "valeurs = corrélations moyennées au sein des pays",
        legend="Thème de la question"),
}

for lang in LANGS:
    T = STR_6A[lang]
    suffix = "_fr" if lang == "fr" else ""
    with plt.rc_context({
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "axes.edgecolor": "#c9c9c9",
            "text.color": INK, "axes.labelcolor": INK}):

        y = np.arange(len(pol))
        fig, ax = plt.subplots(figsize=(11.2, 10.5))
        fig.subplots_adjust(left=0.46, right=0.975, top=0.775, bottom=0.09)

        ax.barh(y, pol["r_conservative"], height=0.68, color=bar_colors, zorder=3)

        # category legend (only categories actually present, most common first)
        cats_present = [c for c in CAT_COLORS if c in set(pol["category"])]
        handles = [Patch(facecolor=CAT_COLORS[c], label=cat_name(c, lang))
                   for c in cats_present]
        ax.legend(handles=handles, title=T["legend"], loc="lower right",
                  bbox_to_anchor=(1.0, 0.045), frameon=True, framealpha=0.95,
                  edgecolor="#d9d9d9", fontsize=9.5, title_fontsize=10, borderpad=0.9)

        # value labels at bar ends
        for yi, v in zip(y, pol["r_conservative"]):
            ax.text(v + 0.0015, yi, f"{v:.02f}".lstrip("0"), va="center", ha="left",
                    fontsize=8.5, color=GREY, zorder=4)

        ax.set_yticks(y)
        ax.set_yticklabels([mag_label(q, lang) for q in pol["question"]], fontsize=10.5)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=0, labelsize=9.5, colors=GREY)

        xmax = float(pol["r_conservative"].max()) * 1.16
        xmin = -0.020   # tight liberal gutter: keeps the split, no bars land here
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(-1.5, len(pol) - 0.3)   # extra room at the bottom for the caption
        ax.axvline(0, color="#2b2b2b", lw=1.1, zorder=4)   # liberal|conservative divide
        ax.set_xticks(np.arange(0, xmax, 0.02))
        ax.grid(axis="x", color="#e2e2e2", lw=0.8, zorder=0)
        for s in ["top", "right", "left", "bottom"]:
            ax.spines[s].set_visible(False)

        # --- header: title, subtitle ---
        fig.text(0.025, 0.915, T["title"], fontsize=21, fontweight="bold", color=INK)
        fig.text(0.025, 0.874, T["sub"], fontsize=13.5, color=INK)
        fig.text(0.025, 0.846, T["note"], fontsize=10, color=GREY)

        # horizontal axis: liberal pole to the LEFT, conservative to the RIGHT
        cap_fs = 10.5 if lang == "en" else 9.6
        fig.text(0.46, 0.792, T["lib"], ha="left", va="bottom",
                 fontsize=cap_fs, color=ECON_BLUE)
        ax.text(0.003, -0.95, T["con"], ha="left", va="center",
                fontsize=cap_fs, color=ECON_RED, clip_on=False)

        fig.text(0.46, 0.045, T["xlab"], fontsize=10, color=GREY)
        fig.text(0.025, 0.015, T["src"], fontsize=8.5, color=GREY)

        fig.savefig(os.path.join(OUT_DIR, f"fig_top_predictors{suffix}.png"), dpi=200)
        plt.close(fig)

# console: which top predictors are non-political and thus omitted from 6a
neutral_top = res.head(TOP_N)[~res.head(TOP_N)["is_political"]]
if len(neutral_top):
    print(f"\nNon-political top predictors omitted from the polarized figure "
          "(no left-right pole):")
    print(neutral_top[["question", "text", "r_within"]].to_string(index=False))

# 6b. Heatmap: top predictors x countries, clustering BOTH countries and questions
hm = percountry_r.loc[top_q, country_strength.index]
ncol = hm.shape[1]
nrow = hm.shape[0]

# cluster countries (columns) and questions (rows) by their correlation profiles
Zc = linkage(hm.T.fillna(0.0).values, method="ward")   # countries
Zq = linkage(hm.fillna(0.0).values,   method="ward")   # questions

STR_6B = {
    "en": dict(
        title="The geography of value-driven fertility",
        sub="Per-country correlation of each value with number of children; "
            "countries and questions clustered by pattern (respondents aged over 45)",
        cbar="Spearman correlation with number of children",
        legend="Question theme",
        src="Source: World Values Survey, wave 7  ·  blue = the answer goes with "
            "fewer children, red = with more"),
    "fr": dict(
        title="La géographie d'une fécondité guidée par les valeurs",
        sub="Corrélation par pays de chaque valeur avec le nombre d'enfants ; "
            "pays et questions regroupés par profil (répondants de plus de 45 ans)",
        cbar="Corrélation de Spearman avec le nombre d'enfants",
        legend="Thème de la question",
        src="Source : World Values Survey, vague 7  ·  bleu = la réponse va avec "
            "moins d'enfants, rouge = avec plus"),
}

for lang in LANGS:
    T = STR_6B[lang]
    suffix = "_fr" if lang == "fr" else ""
    with plt.rc_context({
            "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
            "text.color": "#121212"}):

        fig = plt.figure(figsize=(max(17, 0.26 * ncol), 12))
        gs = GridSpec(2, 3, height_ratios=[1, 6.5], width_ratios=[7, 55, 1.2],
                      hspace=0.02, wspace=0.02,
                      left=0.40, right=0.94, top=0.91, bottom=0.14)
        ax_leg = fig.add_subplot(gs[0, 0]); ax_leg.axis("off")
        ax_dc  = fig.add_subplot(gs[0, 1])   # country dendrogram (top)
        ax_dq  = fig.add_subplot(gs[1, 0])   # question dendrogram (left) + row labels
        ax_h   = fig.add_subplot(gs[1, 1])   # heatmap
        ax_c   = fig.add_subplot(gs[1, 2])   # colorbar

        # country dendrogram: leaves at x = 10*i+5, spanning 0..10*ncol
        dc = dendrogram(Zc, ax=ax_dc, no_labels=True,
                        color_threshold=0.7 * Zc[:, 2].max(),
                        above_threshold_color="#b0b0b0")
        order_c = dc["leaves"]
        ax_dc.set_xlim(0, 10 * ncol); ax_dc.axis("off")

        # question dendrogram: horizontal, leaves at y = 10*i+5, spanning 0..10*nrow
        dq = dendrogram(Zq, ax=ax_dq, orientation="left", no_labels=True,
                        color_threshold=0.7 * Zq[:, 2].max(),
                        above_threshold_color="#b0b0b0")
        order_r = dq["leaves"]
        ax_dq.set_ylim(0, 10 * nrow)
        ax_dq.set_xticks([])
        for s in ax_dq.spines.values():
            s.set_visible(False)

        hm2 = hm.iloc[order_r, order_c]     # reorder rows & columns to the clusterings
        im = ax_h.imshow(hm2.values, origin="lower", aspect="auto", cmap="RdBu_r",
                         vmin=-0.4, vmax=0.4, extent=[0, 10 * ncol, 0, 10 * nrow])
        ax_h.set_xticks([10 * i + 5 for i in range(ncol)])
        ax_h.set_xticklabels([cty_name(c, lang) for c in hm2.columns],
                             rotation=90, fontsize=7)
        ax_h.set_yticks([]); ax_h.tick_params(length=0)
        for s in ax_h.spines.values():
            s.set_visible(False)

        # row labels on the question dendrogram, colored by theme
        ax_dq.set_yticks([10 * i + 5 for i in range(nrow)])
        ax_dq.set_yticklabels([qtext(q, lang) for q in hm2.index], fontsize=8.5)
        ax_dq.tick_params(axis="y", length=0)
        for lbl, q in zip(ax_dq.get_yticklabels(), hm2.index):
            lbl.set_color(CAT_COLORS.get(dict_questions[q]["category"], "#5b5b5b"))

        cb = fig.colorbar(im, cax=ax_c)
        cb.set_label(T["cbar"], fontsize=9)
        cb.ax.tick_params(labelsize=8)

        # theme legend (colors of the row labels) in the top-left corner
        cats_row = [c for c in CAT_COLORS if c in {dict_questions[q]["category"]
                                                   for q in hm2.index}]
        ax_leg.legend(handles=[Patch(facecolor=CAT_COLORS[c], label=cat_name(c, lang))
                               for c in cats_row],
                      title=T["legend"], loc="center", frameon=False,
                      fontsize=9, title_fontsize=9.5)

        fig.text(0.055, 0.965, T["title"], fontsize=19, fontweight="bold")
        fig.text(0.055, 0.945, T["sub"], fontsize=11, color="#5b5b5b")
        fig.text(0.055, 0.02, T["src"], fontsize=9, color="#5b5b5b")

        fig.savefig(os.path.join(OUT_DIR, f"fig_predictors_by_country{suffix}.png"),
                    dpi=170)
        plt.close(fig)

# 6c. Country strength bar, magazine style (matches the polarized chart)
ECON_RED, ECON_BLUE, INK, GREY = "#E3120B", "#2166ac", "#121212", "#5b5b5b"

def fam_hex(code):
    rgb = fam_colors.get(country_groups_map.get(code, ""), None)
    return to_hex(rgb) if rgb is not None else "#9aa0a6"

STR_6C = {
    "en": dict(
        title="Where values shape family size",
        sub="How strongly the top fertility-linked values track number of children, "
            "by country",
        xlab=f"Mean |Spearman| of the top {TOP_N} predictors with number of children",
        src="Source: World Values Survey, wave 7  ·  respondents aged over 45  ·  "
            "color = cultural/language family",
        legend="Cultural / language family"),
    "fr": dict(
        title="Où les valeurs façonnent la taille des familles",
        sub="À quel point les principales valeurs liées à la fécondité suivent le "
            "nombre d'enfants, par pays",
        xlab=f"|Spearman| moyen des {TOP_N} principaux prédicteurs avec le nombre d'enfants",
        src="Source : World Values Survey, vague 7  ·  répondants de plus de 45 ans  ·  "
            "couleur = famille culturelle/linguistique",
        legend="Famille culturelle / linguistique"),
}

cs = country_strength.iloc[::-1]              # weakest at bottom -> strongest on top
n = len(cs)
colors = [fam_hex(c) for c in cs.index]
fams_present = [f for f in fam_colors
                if f in {country_groups_map.get(c) for c in cs.index}]

for lang in LANGS:
    T = STR_6C[lang]
    suffix = "_fr" if lang == "fr" else ""
    with plt.rc_context({
            "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
            "text.color": INK, "axes.labelcolor": INK}):

        y = np.arange(n)
        fig, ax = plt.subplots(figsize=(9.6, 15))
        fig.subplots_adjust(left=0.30, right=0.94, top=0.90, bottom=0.055)

        ax.barh(y, cs.values, height=0.72, color=colors, zorder=3)
        for yi, v in zip(y, cs.values):
            ax.text(v + 0.0016, yi, f"{v:.02f}".lstrip("0"), va="center", ha="left",
                    fontsize=8, color=GREY, zorder=4)

        ax.set_yticks(y)
        ax.set_yticklabels([cty_name(c, lang) for c in cs.index], fontsize=8.5)
        ax.set_ylim(-0.7, n - 0.3)
        ax.set_xlim(0, cs.max() * 1.12)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=0, labelsize=9, colors=GREY)
        ax.grid(axis="x", color="#e2e2e2", lw=0.8, zorder=0)
        for s in ["top", "right", "left", "bottom"]:
            ax.spines[s].set_visible(False)

        handles = [Patch(facecolor=to_hex(fam_colors[f]), label=fam_name(f, lang))
                   for f in fams_present]
        ax.legend(handles=handles, title=T["legend"], loc="lower right",
                  frameon=True, framealpha=0.95, edgecolor="#d9d9d9",
                  fontsize=9, title_fontsize=9.5)

        fig.text(0.025, 0.945, T["title"], fontsize=20, fontweight="bold", color=INK)
        fig.text(0.025, 0.925, T["sub"], fontsize=12, color=INK)
        fig.text(0.30, 0.035, T["xlab"], fontsize=9.5, color=GREY)
        fig.text(0.025, 0.012, T["src"], fontsize=8.5, color=GREY)

        fig.savefig(os.path.join(OUT_DIR, f"fig_country_strength{suffix}.png"), dpi=200)
        plt.close(fig)

print("\nWrote:")
for f in ["fertility_predictors_worldwide.csv", "fertility_percountry_corr.csv",
          "fertility_country_strength.csv",
          "fig_top_predictors.png", "fig_top_predictors_fr.png",
          "fig_predictors_by_country.png", "fig_predictors_by_country_fr.png",
          "fig_country_strength.png", "fig_country_strength_fr.png"]:
    print("  ", os.path.join(OUT_DIR, f))
