"""
============================================================================
 Proyecto Final - Ecuaciones Diferenciales 1
 Metodos numericos: Euler y Runge-Kutta de 4to orden (RK4)
----------------------------------------------------------------------------
 Implementacion VECTORIZADA: el mismo codigo resuelve
   - EDs escalares de primer orden
   - EDs de segundo orden (reducidas a un sistema de dos ecuaciones)
   - Sistemas lineales 2x2
   - Sistemas no lineales 2x2 (modelo de competencia)
 La idea clave: y0 puede ser un numero o un vector. Si se trabaja siempre
 con arreglos de numpy, un solo metodo cubre todos los casos.
============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")            # backend sin ventana (para guardar PNG)
import matplotlib.pyplot as plt

OUT = "C:/Users/ginna/Downloads"

# ---------------------------------------------------------------------------
# Exponencial de matriz e^{A t} usando SOLO numpy (descomposicion espectral).
# Sirve para la solucion EXACTA de los sistemas lineales y' = A y -> e^{At} y0.
# ---------------------------------------------------------------------------
def matrix_exp(A, t):
    vals, V = np.linalg.eig(A)                 # valores y vectores propios
    E = V @ np.diag(np.exp(vals * t)) @ np.linalg.inv(V)
    return E.real                              # la parte imaginaria es ruido numerico


# ===========================================================================
# 1) METODOS NUMERICOS  (f(t, y) -> dy/dt ; y puede ser escalar o vector)
# ===========================================================================

def euler(f, t0, y0, h, n):
    """Metodo de Euler explicito.
       Devuelve t con forma (n+1,) y Y con forma (n+1, dim)."""
    y0 = np.atleast_1d(np.asarray(y0, dtype=float))
    t = t0 + h * np.arange(n + 1)
    Y = np.zeros((n + 1, y0.size))
    Y[0] = y0
    for i in range(n):
        Y[i + 1] = Y[i] + h * np.asarray(f(t[i], Y[i]), dtype=float)
    return t, Y


def rk4(f, t0, y0, h, n):
    """Runge-Kutta clasico de 4to orden.
       Devuelve t con forma (n+1,) y Y con forma (n+1, dim)."""
    y0 = np.atleast_1d(np.asarray(y0, dtype=float))
    t = t0 + h * np.arange(n + 1)
    Y = np.zeros((n + 1, y0.size))
    Y[0] = y0
    for i in range(n):
        ti, yi = t[i], Y[i]
        k1 = np.asarray(f(ti,         yi),               dtype=float)
        k2 = np.asarray(f(ti + h/2.0, yi + (h/2.0)*k1),  dtype=float)
        k3 = np.asarray(f(ti + h/2.0, yi + (h/2.0)*k2),  dtype=float)
        k4 = np.asarray(f(ti + h,     yi + h*k3),        dtype=float)
        Y[i + 1] = yi + (h/6.0) * (k1 + 2*k2 + 2*k3 + k4)
    return t, Y


# ===========================================================================
# 2) DEFINICION DE LOS PROBLEMAS
#    Cada uno trae: f, condicion inicial, intervalo, paso y solucion exacta.
# ===========================================================================

# --- Primer orden -----------------------------------------------------------
# P1:  y' + y = x   ->   y' = x - y ,  y(0)=4     (variable independiente x)
#      Exacta:  y(x) = x - 1 + 5 e^{-x}
def f_P1(x, y): return np.array([x - y[0]])
def sol_P1(x):  return x - 1.0 + 5.0*np.exp(-x)

# P2:  y' + 2y = 1  ->  y' = 1 - 2y ,  y(0)=5/2
#      Exacta:  y(t) = 1/2 + 2 e^{-2t}
def f_P2(t, y): return np.array([1.0 - 2.0*y[0]])
def sol_P2(t):  return 0.5 + 2.0*np.exp(-2.0*t)

# --- Segundo orden (y1=y, y2=y') -------------------------------------------
# P3:  4y'' + 4y' + 17y = 0 ,  y(0)=-1, y'(0)=2
#      y'' = -y' - 4.25 y     ;  raices -0.5 +- 2i (oscilacion amortiguada)
#      Exacta:  y(t) = e^{-0.5 t} ( -cos 2t + 0.75 sin 2t )
def f_P3(t, y): return np.array([y[1], -y[1] - 4.25*y[0]])
def sol_P3(t):  return np.exp(-0.5*t)*(-np.cos(2*t) + 0.75*np.sin(2*t))

# P4:  4y'' - 4y' - 3y = 0 ,  y(0)=1, y'(0)=5
#      y'' = y' + 0.75 y      ;  raices 3/2 y -1/2 (crece como e^{1.5t})
#      Exacta:  y(t) = 2.75 e^{1.5 t} - 1.75 e^{-0.5 t}
def f_P4(t, y): return np.array([y[1], y[1] + 0.75*y[0]])
def sol_P4(t):  return 2.75*np.exp(1.5*t) - 1.75*np.exp(-0.5*t)

# --- Sistemas lineales 2x2  (y = [x, y]) ------------------------------------
# La solucion EXACTA de y' = A y es  y(t) = matrix_exp(A, t) @ y0.
# P5:  x' = 3x - 5y ,  y' = 4x + 8y ,  (1,1)   -> valores propios 5.5 +- i*3.71
A5 = np.array([[3.0, -5.0], [4.0, 8.0]])
def f_P5(t, y): return A5 @ y
def sol_P5(t, y0): return np.array([matrix_exp(A5, ti) @ y0 for ti in np.atleast_1d(t)])

# P6:  x' = 4x - 7y ,  y' = 5x ,       (1,2)   -> valores propios 2 +- i*5.57
A6 = np.array([[4.0, -7.0], [5.0, 0.0]])
def f_P6(t, y): return A6 @ y
def sol_P6(t, y0): return np.array([matrix_exp(A6, ti) @ y0 for ti in np.atleast_1d(t)])

# --- Sistema NO lineal 2x2 (modelo de competencia, Zill) --------------------
# dx/dt = x(1 - 0.1x - 0.05y)
# dy/dt = y(1.7 - 0.1y - 0.15x)
# Sin solucion analitica. Equilibrio de coexistencia en (6, 8).
def f_P7(t, y):
    x, yy = y
    return np.array([x*(1 - 0.1*x - 0.05*yy),
                     yy*(1.7 - 0.1*yy - 0.15*x)])


# ===========================================================================
# 3) UTILIDADES DE COMPARACION Y GRAFICA
# ===========================================================================

def error_abs(Y_num, y_exact_vals):
    """Error absoluto maximo respecto a la solucion exacta (primera componente)."""
    return np.max(np.abs(Y_num[:, 0] - y_exact_vals))


def graficar_escalar(nombre, titulo, f, y0, t0, tf, h, sol, var="t"):
    """Resuelve con Euler y RK4, compara con la exacta y guarda figura."""
    n = int(round((tf - t0)/h))
    t, Ye = euler(f, t0, y0, h, n)
    _, Yr = rk4(f, t0, y0, h, n)
    ye = sol(t)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(t, ye, "k-", lw=2, label="Analitica")
    ax1.plot(t, Ye[:, 0], "o--", ms=4, label="Euler")
    ax1.plot(t, Yr[:, 0], "s:", ms=4, label="RK4")
    ax1.set_title(f"{titulo}  (h={h})"); ax1.set_xlabel(var); ax1.set_ylabel("y")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.semilogy(t, np.abs(Ye[:, 0]-ye)+1e-16, "o--", ms=4, label="Euler")
    ax2.semilogy(t, np.abs(Yr[:, 0]-ye)+1e-16, "s:", ms=4, label="RK4")
    ax2.set_title("Error absoluto (escala log)"); ax2.set_xlabel(var)
    ax2.set_ylabel("|y_num - y_exact|"); ax2.legend(); ax2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/{nombre}.png", dpi=130); plt.close(fig)

    print(f"  {titulo}:  err Euler = {error_abs(Ye, ye):.3e}   "
          f"err RK4 = {error_abs(Yr, ye):.3e}")


def graficar_sistema_lineal(nombre, titulo, f, sol, y0, t0, tf, h):
    n = int(round((tf - t0)/h))
    t, Ye = euler(f, t0, y0, h, n)
    _, Yr = rk4(f, t0, y0, h, n)
    ex = sol(t, np.asarray(y0, float))   # (n+1, 2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(t, ex[:, 0], "k-", lw=2, label="x analitica")
    ax1.plot(t, ex[:, 1], "k--", lw=2, label="y analitica")
    ax1.plot(t, Yr[:, 0], "s:", ms=3, label="x RK4")
    ax1.plot(t, Yr[:, 1], "^:", ms=3, label="y RK4")
    ax1.set_title(f"{titulo}  (h={h})"); ax1.set_xlabel("t"); ax1.legend(); ax1.grid(alpha=0.3)

    eE = np.max(np.abs(Ye-ex), axis=1); eR = np.max(np.abs(Yr-ex), axis=1)
    ax2.semilogy(t, eE+1e-16, "o--", ms=3, label="Euler")
    ax2.semilogy(t, eR+1e-16, "s:", ms=3, label="RK4")
    ax2.set_title("Error absoluto (max de las 2 comp.)"); ax2.set_xlabel("t")
    ax2.legend(); ax2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/{nombre}.png", dpi=130); plt.close(fig)
    print(f"  {titulo}:  err Euler = {np.max(eE):.3e}   err RK4 = {np.max(eR):.3e}")


# ===========================================================================
# 4) EJECUCION DE TODOS LOS CASOS
# ===========================================================================
print("="*64)
print("PRIMER ORDEN")
graficar_escalar("P1_primer_orden", "P1: y' = x - y", f_P1, [4.0], 0, 5, 0.25, sol_P1, var="x")
graficar_escalar("P2_primer_orden", "P2: y' = 1 - 2y", f_P2, [2.5], 0, 3, 0.20, sol_P2)

print("SEGUNDO ORDEN")
graficar_escalar("P3_segundo_orden", "P3: 4y''+4y'+17y=0", f_P3, [-1.0, 2.0], 0, 6, 0.10, sol_P3)
graficar_escalar("P4_segundo_orden", "P4: 4y''-4y'-3y=0",  f_P4, [1.0, 5.0], 0, 2, 0.05, sol_P4)

print("SISTEMAS LINEALES")
graficar_sistema_lineal("P5_sistema_lineal", "P5: espiral creciente", f_P5, sol_P5, [1.0, 1.0], 0, 1.5, 0.02)
graficar_sistema_lineal("P6_sistema_lineal", "P6: espiral creciente", f_P6, sol_P6, [1.0, 2.0], 0, 2.0, 0.02)

# ---------------------------------------------------------------------------
# P7: sistema NO lineal. No hay analitica -> se usa RK4 muy fino como referencia
#      y se verifica convergencia al equilibrio (6, 8).
# ---------------------------------------------------------------------------
print("SISTEMA NO LINEAL (competencia)")
t0, tf = 0.0, 40.0
h_ref = 0.005
n_ref = int(round((tf - t0)/h_ref))
t_ref, Y_ref = rk4(f_P7, t0, [1.0, 1.0], h_ref, n_ref)

# Convergencia: error de Euler y RK4 (vs referencia fina) al achicar h
print("  Convergencia hacia la referencia fina (RK4, h=0.005):")
print(f"  {'h':>8} | {'err Euler':>12} | {'err RK4':>12}")
for h in [0.4, 0.2, 0.1, 0.05]:
    n = int(round((tf - t0)/h))
    tE, YE = euler(f_P7, t0, [1.0, 1.0], h, n)
    tR, YR = rk4(f_P7, t0, [1.0, 1.0], h, n)
    ref_E = np.array([Y_ref[np.argmin(np.abs(t_ref-ti))] for ti in tE])
    ref_R = np.array([Y_ref[np.argmin(np.abs(t_ref-ti))] for ti in tR])
    print(f"  {h:8.3f} | {np.max(np.abs(YE-ref_E)):12.3e} | {np.max(np.abs(YR-ref_R)):12.3e}")

print(f"  Estado final RK4 (t=40):  x={Y_ref[-1,0]:.4f}  y={Y_ref[-1,1]:.4f}   (equilibrio teorico: 6, 8)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(t_ref, Y_ref[:, 0], label="x(t) especie 1")
ax1.plot(t_ref, Y_ref[:, 1], label="y(t) especie 2")
ax1.axhline(6, ls=":", c="gray"); ax1.axhline(8, ls=":", c="gray")
ax1.set_title("P7: modelo de competencia (RK4)"); ax1.set_xlabel("t (anios)")
ax1.set_ylabel("poblacion (miles)"); ax1.legend(); ax1.grid(alpha=0.3)

ax2.plot(Y_ref[:, 0], Y_ref[:, 1])
ax2.plot(1, 1, "go", label="inicio (1,1)")
ax2.plot(6, 8, "r*", ms=14, label="equilibrio (6,8)")
ax2.set_title("Plano de fase"); ax2.set_xlabel("x"); ax2.set_ylabel("y")
ax2.legend(); ax2.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f"{OUT}/P7_no_lineal.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------------------
# Error RELATIVO para las soluciones que crecen (P4, P5, P6).
# Se normaliza por la magnitud maxima de la solucion: es la medida justa
# cuando la solucion alcanza valores grandes (el error absoluto solo
# resultaria enganoso). Se evita dividir punto a punto por valores cercanos
# a cero usando el pico de la solucion como referencia.
# ---------------------------------------------------------------------------
print("ERROR RELATIVO (solo casos de solucion creciente)")
def _rel(f, y0, t0, tf, h, sol, sistema=False):
    n = int(round((tf - t0)/h))
    _, YE = euler(f, t0, y0, h, n); _, YR = rk4(f, t0, y0, h, n)
    tt = t0 + h*np.arange(n+1)
    ex = sol(tt, np.asarray(y0, float)) if sistema else sol(tt).reshape(-1, 1)
    YEc = YE if sistema else YE[:, :1]
    YRc = YR if sistema else YR[:, :1]
    mag = np.max(np.abs(ex))
    reE = 100*np.max(np.abs(YEc - ex))/mag
    reR = 100*np.max(np.abs(YRc - ex))/mag
    return reE, reR, mag

for nom, a in [("P4", (f_P4, [1.,5.], 0, 2, 0.05, sol_P4, False)),
               ("P5", (f_P5, [1.,1.], 0, 1.5, 0.02, sol_P5, True)),
               ("P6", (f_P6, [1.,2.], 0, 2, 0.02, sol_P6, True))]:
    reE, reR, mag = _rel(*a)
    print(f"  {nom}: solucion llega a ~{mag:8.1f}  |  Euler {reE:5.1f}%  |  RK4 {reR:.4f}%")

print("="*64)
print("Figuras guardadas en", OUT)
