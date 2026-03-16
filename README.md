# Codigo-Arbol-Binomial
Codigo Arbol Binomial
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import TextBox, Button, RadioButtons
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════
#  TEMA VISUAL
# ══════════════════════════════════════════════════════════════════
C = {
    "bg":      "#f5f0e8",
    "surface": "#fffdf7",
    "surface2":"#ede8dc",
    "border":  "#d4c9b0",
    "verde":   "#1a472a",
    "verde2":  "#2d6a4f",
    "gold":    "#b8860b",
    "rojo":    "#8b1a1a",
    "text":    "#1a1a0e",
    "muted":   "#6b6250",
    "error":   "#c0392b",
}

plt.rcParams.update({
    "font.family":      "DejaVu Serif",
    "figure.facecolor": C["bg"],
    "axes.facecolor":   C["surface"],
    "axes.edgecolor":   C["border"],
    "text.color":       C["text"],
    "xtick.color":      C["muted"],
    "ytick.color":      C["muted"],
    "grid.color":       C["border"],
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
})


# ══════════════════════════════════════════════════════════════════
#  MODELO BINOMIAL CRR
# ══════════════════════════════════════════════════════════════════
class OpcionAmericana:
    def __init__(self, S0, K, T, r, sigma, n, tipo="call"):
        self.S0, self.K, self.T = S0, K, T
        self.r, self.sigma, self.n = r, sigma, n
        self.tipo = tipo.lower()
        self.dt   = T / n
        self.u    = np.exp(sigma * np.sqrt(self.dt))
        self.d    = 1.0 / self.u
        self.p    = (np.exp(r * self.dt) - self.d) / (self.u - self.d)
        self.disc = np.exp(-r * self.dt)

    def _intrin(self, S):
        if self.tipo == "call":
            return np.maximum(S - self.K, 0)
        return np.maximum(self.K - S, 0)

    def valorar(self):
        n = self.n
        S = np.zeros((n+1, n+1))
        for i in range(n+1):
            for j in range(i+1):
                S[j, i] = self.S0 * (self.u**(i-j)) * (self.d**j)
        V = np.zeros((n+1, n+1))
        V[:, n] = self._intrin(S[:, n])
        for i in range(n-1, -1, -1):
            for j in range(i+1):
                cont = self.disc * (self.p*V[j,i+1] + (1-self.p)*V[j+1,i+1])
                exer = float(self._intrin(np.array([S[j, i]]))[0])
                V[j, i] = max(cont, exer)
        return V[0, 0], S, V

    def griegos(self):
        val, S, V = self.valorar()
        delta = gamma = theta = vega = None

        if self.n >= 1:
            delta = (V[0,1]-V[1,1]) / (S[0,1]-S[1,1])

        if self.n >= 2:
            du    = (V[0,2]-V[1,2]) / (S[0,2]-S[1,2])
            dd    = (V[1,2]-V[2,2]) / (S[1,2]-S[2,2])
            gamma = (du-dd) / (0.5*(S[0,2]-S[2,2]))
            theta = (V[1,2]-V[0,0]) / (2*self.dt) / 365

        # Vega: diferencia finita sobre sigma (bump de 1%)
        ds = 0.01
        op_up = OpcionAmericana(self.S0, self.K, self.T, self.r,
                                self.sigma + ds, self.n, self.tipo)
        op_dn = OpcionAmericana(self.S0, self.K, self.T, self.r,
                                self.sigma - ds, self.n, self.tipo)
        v_up, _, _ = op_up.valorar()
        v_dn, _, _ = op_dn.valorar()
        # Vega expresada por cada punto porcentual de volatilidad (por 1%)
        vega = (v_up - v_dn) / (2 * ds) * 0.01

        return val, delta, gamma, theta, vega

    @property
    def moneyness(self):
        if self.S0 == self.K: return "At the Money (ATM)"
        if self.tipo == "call":
            return "In the Money (ITM)" if self.S0 > self.K else "Out of the Money (OTM)"
        return "In the Money (ITM)" if self.S0 < self.K else "Out of the Money (OTM)"


# ══════════════════════════════════════════════════════════════════
#  VENTANA DE RESULTADOS
# ══════════════════════════════════════════════════════════════════
def abrir_resultados(S0, K, T, r, sigma, n, tipo):
    t_inicio = time.perf_counter()

    op = OpcionAmericana(S0, K, T, r, sigma, n, tipo)
    valor, S_tree, V_tree = op.valorar()
    val, delta, gamma, theta, vega = op.griegos()
    intrin  = float(op._intrin(np.array([S0]))[0])
    t_val   = max(0.0, valor - intrin)
    acol    = C["verde"] if tipo == "call" else C["rojo"]

    t_ejec = time.perf_counter() - t_inicio   # segundos

    fig = plt.figure(figsize=(17, 9.5), facecolor=C["bg"])
    fig.canvas.manager.set_window_title("Resultados · Opciones Americanas")

    # Cabecera principal
    fig.text(0.5, 0.982,
             f"Opción {tipo.upper()} Americana  ·  "
             f"S₀={S0}  K={K}  T={T}a  r={r*100:.1f}%  σ={sigma*100:.1f}%  n={n}",
             ha="center", fontsize=13, fontweight="bold", color=C["text"])
    fig.text(0.5, 0.962,
             f"Método CRR  ·  {op.moneyness}  ·  "
             f"u={op.u:.4f}   d={op.d:.4f}   p={op.p:.4f}   "
             f"⏱ Tiempo de cálculo: {t_ejec*1000:.2f} ms",
             ha="center", fontsize=9.5, color=C["muted"], style="italic")

    # Línea separadora bajo cabecera
    ax_sep = fig.add_axes([0.03, 0.950, 0.94, 0.002])
    ax_sep.set_facecolor(C["border"]); ax_sep.axis("off")

    gs = gridspec.GridSpec(1, 2, figure=fig,
                           left=0.03, right=0.97,
                           top=0.890, bottom=0.04,
                           wspace=0.06)

    ax_tree = fig.add_subplot(gs[0, 0])
    ax_res  = fig.add_subplot(gs[0, 1])

    _draw_tree(ax_tree, S_tree, V_tree)
    _draw_results_panel(ax_res, valor, intrin, t_val,
                        delta, gamma, theta, vega,
                        tipo, acol, t_ejec)

    plt.show()


# ══════════════════════════════════════════════════════════════════
#  PANELES GRÁFICOS
# ══════════════════════════════════════════════════════════════════
def _draw_tree(ax, S, V, steps=6):
    ax.axis("off")
    ax.set_facecolor(C["surface"])

    def ny(i, j): return (i / 2 - j) * 0.85

    ymax = steps * 0.85 / 2 + 0.5
    ax.set_xlim(-0.6, steps + 0.6)
    ax.set_ylim(-ymax - 0.55, ymax + 0.55)

    # Título dentro del panel (no set_title para evitar solapamiento)
    ax.text((steps) / 2, ymax + 0.38,
            "Árbol Binomial · primeros 6 pasos  "
            "(superior: opción  ·  inferior: subyacente)",
            ha="center", va="center", fontsize=9,
            color=C["muted"], style="italic")

    for i in range(steps):
        for j in range(i+1):
            ax.plot([i, i+1], [ny(i,j), ny(i+1,j)],   color=C["border"], lw=0.9, zorder=1)
            ax.plot([i, i+1], [ny(i,j), ny(i+1,j+1)], color=C["border"], lw=0.9, zorder=1)

    for i in range(steps+1):
        for j in range(i+1):
            x, y   = i, ny(i, j)
            v_opt  = V[j, i]
            v_sub  = S[j, i]
            at_exp = (i == steps)
            fc = C["verde"] if at_exp else (C["surface"] if v_opt > 0 else C["surface2"])
            ec = C["verde"] if at_exp else C["border"]
            lw = 2.0 if i == 0 else 0.8
            box = FancyBboxPatch((x-.36, y-.22), .72, .44,
                                 boxstyle="round,pad=0.02",
                                 fc=fc, ec=ec, lw=lw, zorder=2)
            ax.add_patch(box)
            tc = "#f5f0e8" if at_exp else C["verde"]
            mc = "#f5f0e8" if at_exp else C["muted"]
            ax.text(x, y+0.07, f"${v_opt:.2f}",
                    ha="center", va="center", fontsize=7,
                    fontweight="bold", color=tc, zorder=3)
            ax.text(x, y-0.10, f"{v_sub:.1f}",
                    ha="center", va="center", fontsize=6,
                    color=mc, zorder=3)

    for i in range(steps+1):
        ax.text(i, -ymax - 0.25, f"t={i}",
                ha="center", fontsize=7, color=C["muted"])


def _draw_results_panel(ax, valor, intrin, t_val,
                        delta, gamma, theta, vega,
                        tipo, acol, t_ejec):
    ax.axis("off")
    ax.set_facecolor(C["surface"])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor(C["border"]); sp.set_linewidth(1.2)

    def row(y, lbl, val_str, vc=C["muted"], fs=11):
        ax.text(0.07, y, lbl, transform=ax.transAxes,
                fontsize=fs, color=C["muted"], va="center")
        ax.text(0.95, y, val_str, transform=ax.transAxes,
                fontsize=fs, color=vc, va="center", ha="right", fontweight="bold")

    def head(y, lbl):
        ax.text(0.07, y, lbl, transform=ax.transAxes,
                fontsize=10, color=C["text"], va="center",
                fontweight="bold", style="italic")

    def sep(y, lw=0.9, alpha=1.0):
        ax.plot([0.05, 0.95], [y, y], transform=ax.transAxes,
                color=C["border"], lw=lw, alpha=alpha)

    # ── Título ──────────────────────────────────────────────────
    ax.text(0.5, 0.965, f"RESULTADO · {tipo.upper()}",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=14, fontweight="bold", color=acol)

    sep(0.935, lw=1.5)

    # ── Prima ───────────────────────────────────────────────────
    ax.text(0.5, 0.870, f"${valor:.4f}",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=38, fontweight="bold", color=acol)
    ax.text(0.5, 0.800, "Prima de la opción",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=10, color=C["muted"], style="italic")

    sep(0.762)

    # ── Descomposición ──────────────────────────────────────────
    head(0.722, "  Descomposición del valor")
    row(0.670, "    Valor intrínseco", f"${intrin:.4f}", C["gold"],    fs=11.5)
    row(0.620, "    Valor temporal",   f"${t_val:.4f}",  C["muted"],   fs=11.5)

    sep(0.580)

    # ── Griegos ─────────────────────────────────────────────────
    head(0.540, "  Griegos")
    row(0.488, "    Δ  Delta",
        f"{delta:.4f}"   if delta is not None else "—", fs=11.5)
    row(0.438, "    Γ  Gamma",
        f"{gamma:.4f}"   if gamma is not None else "—", fs=11.5)
    row(0.388, "    Θ  Theta  (por día)",
        f"{theta:.4f}"   if theta is not None else "—", fs=11.5)
    row(0.338, "    ν  Vega   (por 1% σ)",
        f"{vega:.4f}"    if vega  is not None else "—", fs=11.5)

    sep(0.296)

    # ── Rendimiento ─────────────────────────────────────────────
    head(0.256, "  Rendimiento")
    row(0.204, "    ⏱  Tiempo de cálculo",
        f"{t_ejec*1000:.3f} ms", C["verde2"], fs=11.5)

    sep(0.160)

    # ── Pie ─────────────────────────────────────────────────────
    ax.text(0.5, 0.100, "Árbol Binomial CRR",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=9, color=C["muted"], style="italic")
    ax.text(0.5, 0.058, "Trabajo de Fin de Grado",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=8.5, color=C["border"], style="italic")


# ══════════════════════════════════════════════════════════════════
#  CALCULADORA — VENTANA PRINCIPAL
# ══════════════════════════════════════════════════════════════════
CAMPOS = [
    ("S₀  —  Precio del subyacente ($)",   "S0",    "100"),
    ("K   —  Precio de ejercicio / Strike", "K",     "105"),
    ("T   —  Tiempo al vencimiento (años)", "T",     "1"  ),
    ("r   —  Tasa libre de riesgo (%)",     "r",     "5"  ),
    ("σ   —  Volatilidad implícita (%)",    "sigma", "20" ),
    ("n   —  Número de pasos  (5–500)",     "n",     "50" ),
]

_tipo_sel  = ["put"]
_textboxes = {}
_err_text  = [None]
_btn_ax    = [None]
_fig_main  = [None]


def _on_tipo(label):
    _tipo_sel[0] = label.lower()
    color = C["verde"] if _tipo_sel[0] == "call" else C["rojo"]
    if _btn_ax[0] is not None:
        _btn_ax[0].set_facecolor(color)
    if _fig_main[0] is not None:
        _fig_main[0].canvas.draw_idle()


def _set_error(msg):
    if _err_text[0] is not None:
        _err_text[0].set_text(msg)
        _fig_main[0].canvas.draw_idle()


def _on_calcular(event):
    _set_error("")
    vals = {}
    for _, key, _ in CAMPOS:
        raw = _textboxes[key].text.strip()
        try:
            vals[key] = float(raw)
        except ValueError:
            _set_error(f"⚠  El campo '{key}' no es un número válido.")
            return

    S0, K, T = vals["S0"], vals["K"], vals["T"]
    r_pct, s_pct, n = vals["r"], vals["sigma"], int(vals["n"])

    errs = []
    if S0 <= 0:    errs.append("S₀>0")
    if K  <= 0:    errs.append("K>0")
    if T  <= 0:    errs.append("T>0")
    if s_pct <= 0: errs.append("σ>0")
    if not (5 <= n <= 500): errs.append("5≤n≤500")
    if errs:
        _set_error("⚠  Revisa: " + "  ·  ".join(errs))
        return

    abrir_resultados(S0, K, T, r_pct/100, s_pct/100, n, _tipo_sel[0])


def lanzar_calculadora():
    fig = plt.figure(figsize=(8.2, 9.0), facecolor=C["bg"])
    fig.canvas.manager.set_window_title("Calculadora · Opciones Americanas")
    _fig_main[0] = fig

    # Cabecera
    fig.text(0.5, 0.965, "VALORACIÓN DE OPCIONES AMERICANAS",
             ha="center", fontsize=14, fontweight="bold", color=C["text"])
    fig.text(0.5, 0.937, "Árbol Binomial (CRR)  ·  Trabajo de Fin de Grado",
             ha="center", fontsize=9, color=C["muted"], style="italic")

    ax_line = fig.add_axes([0.08, 0.920, 0.84, 0.003])
    ax_line.set_facecolor(C["verde"]); ax_line.axis("off")

    # Radio tipo
    fig.text(0.12, 0.900, "TIPO DE OPCIÓN",
             fontsize=8, color=C["muted"], fontweight="bold")
    ax_radio = fig.add_axes([0.12, 0.835, 0.76, 0.062], facecolor=C["surface2"])
    radio = RadioButtons(ax_radio, ["CALL", "PUT"], active=1,
                         activecolor=C["rojo"])
    for lbl in radio.labels:
        lbl.set_fontsize(11); lbl.set_fontweight("bold")
    for sp in ax_radio.spines.values():
        sp.set_edgecolor(C["border"])
    radio.on_clicked(_on_tipo)

    # Campos
    fig.text(0.12, 0.818, "PARÁMETROS DEL MODELO",
             fontsize=8, color=C["muted"], fontweight="bold")

    top0, step = 0.770, 0.088
    for i, (label, key, default) in enumerate(CAMPOS):
        y_lbl = top0 - i * step
        y_box = y_lbl - 0.026
        fig.text(0.12, y_lbl, label, fontsize=9, color=C["text"])
        ax_tb = fig.add_axes([0.12, y_box, 0.76, 0.025], facecolor=C["surface"])
        tb = TextBox(ax_tb, "", initial=default,
                     color=C["surface"], hovercolor="#ece6d8", label_pad=0.01)
        tb.text_disp.set_fontfamily("DejaVu Mono")
        tb.text_disp.set_fontsize(11)
        tb.text_disp.set_color(C["verde"])
        for sp in ax_tb.spines.values():
            sp.set_edgecolor(C["border"]); sp.set_linewidth(0.8)
        _textboxes[key] = tb

    # Botón calcular
    ax_btn = fig.add_axes([0.12, 0.105, 0.76, 0.048])
    _btn_ax[0] = ax_btn
    btn = Button(ax_btn, "Calcular Valor",
                 color=C["rojo"], hovercolor="#a52020")
    btn.label.set_color("#f5f0e8")
    btn.label.set_fontsize(12)
    btn.label.set_fontweight("bold")
    btn.on_clicked(_on_calcular)

    # Mensaje error
    ax_err = fig.add_axes([0.08, 0.064, 0.84, 0.030])
    ax_err.axis("off")
    _err_text[0] = ax_err.text(0.5, 0.5, "",
                                transform=ax_err.transAxes,
                                ha="center", va="center",
                                fontsize=9, color=C["error"])

    ax_bot = fig.add_axes([0.08, 0.055, 0.84, 0.002])
    ax_bot.set_facecolor(C["border"]); ax_bot.axis("off")

    fig.text(0.5, 0.030,
             "Introduce los parámetros y pulsa Calcular · "
             "Se abrirá una nueva ventana con los resultados",
             ha="center", fontsize=8, color=C["muted"], style="italic")

    plt.show()


# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    lanzar_calculadora()
