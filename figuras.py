import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datos import SEDES, AREAS, docentes, requerimiento

BLUE, ORANGE, GREEN, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f9d6b", "#1f2328", "#6b6f76", "#e3e3df"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK})
CORTO = {"Matemática": "Matemática", "Comunicación": "Comunicación", "CyT": "Ciencia y Tecnología", "Historia": "Historia", "Inglés": "Inglés"}

def fig_balance():
    D = docentes()
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.9), dpi=300)
    for ax, k in zip(axs, SEDES):
        req = [requerimiento(a, k) for a in AREAS]
        cap = [D[(D.area == a) & (D.sede_base == k)].hmax.sum() for a in AREAS]
        x = np.arange(len(AREAS)); w = 0.38
        ax.bar(x - w / 2 - 0.01, req, w, color=BLUE, label="Horas requeridas", zorder=3)
        ax.bar(x + w / 2 + 0.01, cap, w, color=ORANGE, label="Capacidad máxima de los docentes locales", zorder=3)
        for xi, (r, c) in enumerate(zip(req, cap)):
            if c < r: ax.text(xi, max(r, c) * 1.04, f"−{r - c}", ha="center", fontsize=7, color=INK)
        ax.set_xticks(x); ax.set_xticklabels([CORTO[a] for a in AREAS], fontsize=6.3, rotation=40, ha="right", rotation_mode="anchor")
        ax.set_title(k, fontsize=9, loc="left"); ax.grid(axis="y", color=GRID, zorder=0); ax.tick_params(length=0)
        ax.set_ylim(0, max(req + cap) * 1.2)
    axs[0].set_ylabel("Horas por semana")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig("fig1_balance.png"); plt.close(fig)

def fig_brechas(mono, sa001):
    ex = mono["exacto"]; nombres = list(ex)
    fig, ax = plt.subplots(figsize=(6.6, 2.7), dpi=300)
    pos = np.arange(len(nombres))
    for off, met, col, src in ((-0.18, "SA", BLUE, sa001), (0.18, "GA", ORANGE, mono["corridas"])):
        data = []
        for n in nombres:
            f = np.array([c[3] for c in src if c[0] == n and c[1] == met]); data.append(100 * (f - ex[n]["Z"]) / ex[n]["Z"])
        bp = ax.boxplot(data, positions=pos + off, widths=0.3, patch_artist=True, showfliers=True,
                        medianprops=dict(color=INK, lw=1), flierprops=dict(marker="o", ms=2.5, mfc=col, mec=col),
                        whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED), boxprops=dict(lw=0.6, color=MUTED))
        for b in bp["boxes"]: b.set_facecolor(col); b.set_alpha(0.85)
    ax.set_xticks(pos); ax.set_xticklabels([n.replace(" ", "\n", 1) for n in nombres], fontsize=7.5)
    ax.set_ylabel("Brecha frente al óptimo (%)"); ax.grid(axis="y", color=GRID, zorder=0); ax.tick_params(length=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="Recocido simulado"), Patch(color=ORANGE, label="Algoritmo genético")], frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout(); fig.savefig("fig2_brechas.png"); plt.close(fig)

def fig_pareto(bi):
    E = np.unique(np.round(np.array(bi["frente"]),4), axis=0); E = E[np.argsort(E[:, 0])]; N = np.array(bi["frente_nsga_med"]); N = N[np.argsort(N[:, 0])]
    fig, ax = plt.subplots(figsize=(5.6, 3.0), dpi=300)
    ax.plot(E[:, 0], E[:, 1], "-o", color=BLUE, ms=3.5, lw=1.3, label=f"Épsilon-restricción con CBC ({len(E)} puntos)", zorder=3)
    ax.plot(N[:, 0], N[:, 1], "s", color=ORANGE, ms=3.2, mfc="none", mew=1, label=f"NSGA-II (ejecución mediana, semilla {bi['semilla_med']})", zorder=4)
    ax.set_xlabel("Horas muertas por traslados por semana"); ax.set_ylabel("Desviación de equidad (horas)")
    ax.grid(color=GRID, zorder=0); ax.tick_params(length=0); ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); fig.savefig("fig3_pareto.png"); plt.close(fig)

if __name__ == "__main__":
    fig_balance()
    mono = json.load(open("res_mono.json")); sa = json.load(open("res_sa001.json")); fig_brechas(mono, sa)
    fig_pareto(json.load(open("res_bi.json")))

def fig_conv(conv, ex):
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5), dpi=300, sharey=False)
    for ax, (n, d) in zip(axs, conv.items()):
        opt = ex[n]["Z"]; x = np.arange(len(d["SA"])) * 50
        ax.plot(x, 100 * (np.array(d["SA"]) - opt) / opt, color=BLUE, lw=1.4, label="Recocido simulado")
        ax.plot(x, 100 * (np.array(d["GA"]) - opt) / opt, color=ORANGE, lw=1.4, label="Algoritmo genético")
        ax.set_yscale("log"); ax.set_title(n, fontsize=8.5, loc="left"); ax.grid(color=GRID, which="both", lw=0.5); ax.tick_params(length=0)
        ax.set_xlabel("Evaluaciones")
    axs[0].set_ylabel("Brecha media (%), escala log."); axs[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig("fig4_conv.png"); plt.close(fig)

PSEUDO = """Entrada: x = horas fuera de sede de cada docente itinerante y destino
 1  reparar(x): valores de 1 o 2 horas -> 0; recortar lo que supere E_i
 2  días de viaje <- techo(x / 8);   traslados <- suma de T · días de viaje
 3  para cada docente i:
 4      mín_i  <- máx(0, H_i mín - fuera_i)
 5      máx_i  <- mín(H_i máx - fuera_i, 8 · días libres_i)
 6      meta_i <- M_i - fuera_i
 7  para cada área a y sede k:
 8      R <- horas requeridas de (a, k) - horas importadas a (a, k)
 9      si R no cabe entre suma de mín y suma de máx: penalizar y recortar R
10      dar mín_i a cada docente local y repartir el resto de R:
11          (1) hasta la meta entera de cada docente (baja la desviación)
12          (2) una hora más donde la fracción de la meta es mayor
13          (3) el sobrante hasta máx_i (sube la desviación)
14      desviación <- desviación + suma de |carga_i - meta_i|
Salida: Z = traslados + 0,15 · desviación + 10 · penalización"""
def fig_pseudo():
    fig = plt.figure(figsize=(4.75, 2.35), dpi=300); fig.patch.set_facecolor("white")
    fig.text(0.015, 0.97, PSEUDO, family="DejaVu Sans Mono", fontsize=7.2, va="top", ha="left", color=INK, linespacing=1.45)
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98]); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_color(MUTED); s.set_linewidth(0.6)
    ax.patch.set_alpha(0); fig.savefig("fig_pseudo.png"); plt.close(fig)
