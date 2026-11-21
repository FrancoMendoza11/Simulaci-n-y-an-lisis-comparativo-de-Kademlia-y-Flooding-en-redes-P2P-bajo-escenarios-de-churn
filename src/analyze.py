"""
Análisis de resultados: gráficos + test estadístico + tabla Tcs/Tp2p correcta.
Fórmulas según apunte U9 SOR2.
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

os.makedirs("results", exist_ok=True)
sns.set_theme(style="whitegrid", font="Arial")

# Parámetros estándar Kademlia (aparte de k=20 de replicación)
ALPHA = 8  # fanout de FIND_NODE (estándar BitTorrent Mainline)

def plot_success_vs_churn(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 6))
    for rep in [True, False]:
        sub = df[df["replication"] == rep]
        grouped = sub.groupby("churn_pct").agg(
            mean=("success_rate", "mean"),
            std=("success_rate", "std")
        ).reset_index()
        label = "Kademlia + replicación k=20" if rep else "Kademlia sin replicación (baseline)"
        ax.errorbar(grouped["churn_pct"], grouped["mean"], yerr=grouped["std"],
                    marker="o", label=label, capsize=5)
    ax.set_xlabel("% Churn por ronda")
    ax.set_ylabel("Tasa de éxito (media ± desvío estándar)")
    ax.set_title("Robustez de Kademlia bajo churn: con vs sin replicación k=20")
    ax.legend()
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig("results/01_success_vs_churn.png", dpi=150)
    print("✓ Gráfico 1: results/01_success_vs_churn.png")

def plot_messages_vs_n(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 6))
    for mode in ["kademlia", "flooding"]:
        sub = df[df["mode"] == mode]
        grouped = sub.groupby("n").agg(
            mean=("avg_messages", "mean"),
            std=("avg_messages", "std")
        ).reset_index()
        ax.errorbar(grouped["n"], grouped["mean"], yerr=grouped["std"],
                    marker="o", capsize=4, label=mode.capitalize())
        if len(grouped) >= 3:
            log_n = np.log(grouped["n"])
            log_m = np.log(grouped["mean"].clip(lower=1))
            slope, intercept, r_value, _, _ = stats.linregress(log_n, log_m)
            fit = np.exp(intercept) * grouped["n"] ** slope
            ax.plot(grouped["n"], fit, "--", alpha=0.6,
                    label=f"{mode} fit: O(N^{slope:.2f}), R²={r_value**2:.3f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("N (nodos, escala log)")
    ax.set_ylabel("Mensajes por búsqueda (escala log)")
    ax.set_title("Complejidad asintótica: Kademlia O(log N) vs Flooding O(N)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/02_messages_vs_n_loglog.png", dpi=150)
    print("✓ Gráfico 2: results/02_messages_vs_n_loglog.png")

def plot_kademlia_vs_flooding(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 6))
    kad = df[(df["mode"] == "kademlia") & (df["replication"] == True)]
    fld = df[df["mode"] == "flooding"]
    for label, sub, marker in [("Kademlia k=20", kad, "o"), ("Flooding TTL=7", fld, "s")]:
        grouped = sub.groupby("churn_pct").agg(
            mean=("success_rate", "mean"), std=("success_rate", "std")
        ).reset_index()
        ax.errorbar(grouped["churn_pct"], grouped["mean"], yerr=grouped["std"],
                    marker=marker, capsize=5, label=label)
    ax.set_xlabel("% Churn")
    ax.set_ylabel("Tasa de éxito")
    ax.set_title("Kademlia con replicación k=20 vs Flooding Gnutella")
    ax.legend()
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig("results/03_kademlia_vs_flooding.png", dpi=150)
    print("✓ Gráfico 3: results/03_kademlia_vs_flooding.png")

def statistical_test(df: pd.DataFrame):
    with_rep = df[(df["mode"] == "kademlia") & (df["replication"] == True)]["success_rate"]
    no_rep = df[(df["mode"] == "kademlia") & (df["replication"] == False)]["success_rate"]
    if len(with_rep) < 2 or len(no_rep) < 2:
        print("⚠ No hay suficientes muestras para el test")
        return
    stat, p_value = stats.mannwhitneyu(with_rep, no_rep, alternative="greater")
    print(f"\n=== TEST ESTADÍSTICO (Mann-Whitney U) ===")
    print(f"H0: no hay diferencia entre con y sin replicación")
    print(f"H1: con replicación k=20 tiene mayor tasa de éxito")
    print(f"U-statistic = {stat:.2f}")
    print(f"p-value = {p_value:.4e}")
    if p_value < 0.05:
        print(f"✓ RECHAZAMOS H0 (p<0.05): la replicación mejora significativamente la robustez")
    else:
        print(f"✗ No podemos rechazar H0")
    return p_value

def table_tcs_tp2p(df: pd.DataFrame):
    """
    Tabla de validación Tcs/Tp2p vs simulación.
    Fórmulas según apunte U9 SOR2:
      Tcs ≈ log₂(N) / log₂(α)  saltos teóricos (α = fanout FIND_NODE = 8)
      Tp2p ≈ Tcs + overhead_transferencia
    En simulación sin transferencia real, Tp2p_sim ≈ mensajes_obs / α (proxy de saltos).
    """
    print("\n=== TABLA DE VALIDACIÓN Tcs/Tp2p vs SIMULACIÓN ===")
    print(f"Fórmula Tcs (apunte U9): Tcs = log₂(N) / log₂(α), con α={ALPHA}")
    print(f"Fórmula Tp2p (apunte U9): Tp2p = max(Tcs + S/U_s, S/min(U_s, d_i))")
    print(f"En simulación sin archivos reales, usamos saltos_sim ≈ mensajes/α como proxy\n")
    print(f"{'N':>8} | {'Tcs teórico':>12} | {'Saltos simulados':>18} | {'Error %':>10} | {'Interpretación'}")
    print("-" * 85)
    kad = df[(df["mode"] == "kademlia") & (df["replication"] == True)]
    for n in sorted(kad["n"].unique()):
        sub = kad[kad["n"] == n]
        avg_msgs = sub["avg_messages"].mean()
        # Cada FIND_NODE contacta hasta α nodos, así que saltos ≈ mensajes/α
        hops_sim = avg_msgs / ALPHA if avg_msgs > 0 else 0
        tcs_theo = np.log2(n) / np.log2(ALPHA) if n > 1 else 0
        error = abs(hops_sim - tcs_theo) / max(tcs_theo, 1e-6) * 100
        # Interpretación
        if error < 20:
            interp = "✓ Ajuste excelente"
        elif error < 50:
            interp = "~ Ajuste aceptable"
        else:
            interp = "⚠ Desvío alto (ver overhead)"
        print(f"{n:>8} | {tcs_theo:>12.2f} | {hops_sim:>18.2f} | {error:>9.1f}% | {interp}")

    print("\nNota: El desvío entre Tcs teórico y saltos simulados se debe al")
    print("overhead de mantenimiento de k-buckets y republicación periódica,")
    print("no modelado en la fórmula teórica del apunte U9.")

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/results.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    print(f"Leídos {len(df)} registros de {args.input}\n")

    plot_success_vs_churn(df)
    plot_messages_vs_n(df)
    plot_kademlia_vs_flooding(df)
    statistical_test(df)
    table_tcs_tp2p(df)
    print("\n✓ Análisis completo. Ver carpeta results/")
