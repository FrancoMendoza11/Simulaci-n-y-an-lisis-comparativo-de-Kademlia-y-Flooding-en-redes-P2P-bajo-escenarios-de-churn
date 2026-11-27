"""
Análisis de resultados: gráficos + test estadístico + tabla Tcs/Tp2p.
Versión FINAL con correcciones del profesor + gráfico desglosado por N.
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
ALPHA = 3

# ============================================================
# GRÁFICO 1: Tasa de éxito vs churn (Kademlia con vs sin replicación)
# ============================================================
def plot_success_vs_churn(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 6))
    kademlia_df = df[df["mode"] == "kademlia"].copy()
    for rep in [True, False]:
        sub = kademlia_df[kademlia_df["replication"] == rep]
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
    ax.set_xticks([2, 10])
    plt.tight_layout()
    plt.savefig("results/01_success_vs_churn.png", dpi=150)
    plt.close()
    print("✓ Gráfico 1: results/01_success_vs_churn.png")

# ============================================================
# GRÁFICO 2: Complejidad asintótica (log-log)
# ============================================================
def plot_messages_vs_n_loglog(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 7))
    kad = df[(df["mode"] == "kademlia") & (df["replication"] == True)]
    kad_grouped = kad.groupby("n").agg(
        mean=("avg_messages", "mean"),
        std=("avg_messages", "std")
    ).reset_index()
    flood = df[df["mode"] == "flooding"]
    flood_grouped = flood.groupby("n").agg(
        mean=("avg_messages", "mean"),
        std=("avg_messages", "std")
    ).reset_index()

    ax.errorbar(kad_grouped["n"], kad_grouped["mean"], yerr=kad_grouped["std"],
                marker="o", label="Kademlia", capsize=5)
    ax.errorbar(flood_grouped["n"], flood_grouped["mean"], yerr=flood_grouped["std"],
                marker="s", label="Flooding", capsize=5)

    n_kad, m_kad = kad_grouped["n"].values, kad_grouped["mean"].values
    log_n = np.log(n_kad)
    
    # Modelo logarítmico
    coef_log = np.polyfit(log_n, m_kad, 1)
    m_log_fit = np.polyval(coef_log, log_n)
    r2_log = 1 - np.sum((m_kad - m_log_fit)**2) / np.sum((m_kad - np.mean(m_kad))**2)
    
    # Modelo potencia
    coef_pow = np.polyfit(log_n, np.log(m_kad), 1)
    m_pow_fit = np.exp(np.polyval(coef_pow, log_n))
    r2_pow = 1 - np.sum((m_kad - m_pow_fit)**2) / np.sum((m_kad - np.mean(m_kad))**2)

    ax.plot(n_kad, m_log_fit, '--', label=f"Kademlia fit log: R²={r2_log:.3f}")
    ax.plot(n_kad, m_pow_fit, ':', label=f"Kademlia fit pot: O(N^{coef_pow[0]:.2f}), R²={r2_pow:.3f}")

    n_flood, m_flood = flood_grouped["n"].values, flood_grouped["mean"].values
    coef_flood = np.polyfit(n_flood, m_flood, 1)
    m_flood_fit = np.polyval(coef_flood, n_flood)
    r2_flood = 1 - np.sum((m_flood - m_flood_fit)**2) / np.sum((m_flood - np.mean(m_flood))**2)
    ax.plot(n_flood, m_flood_fit, '--', label=f"Flooding fit lin: R²={r2_flood:.3f}")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("N (nodos, escala log)")
    ax.set_ylabel("Mensajes por búsqueda (escala log)")
    ax.set_title("Complejidad asintótica: Kademlia vs Flooding")
    ax.legend()
    plt.tight_layout()
    plt.savefig("results/02_messages_vs_n_loglog.png", dpi=150)
    plt.close()
    print("✓ Gráfico 2: results/02_messages_vs_n_loglog.png")
    
    print(f"\n=== COMPARACIÓN DE MODELOS ===")
    print(f"Kademlia: R² log={r2_log:.4f}, R² pot={r2_pow:.4f}")
    print(f"Flooding: R² lin={r2_flood:.4f}")

# ============================================================
# GRÁFICO 3: Kademlia vs Flooding (tasa de éxito)
# ============================================================
def plot_kademlia_vs_flooding(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 6))
    kad = df[(df["mode"] == "kademlia") & (df["replication"] == True)]
    kad_grouped = kad.groupby("churn_pct").agg(
        mean=("success_rate", "mean"),
        std=("success_rate", "std")
    ).reset_index()
    flood = df[df["mode"] == "flooding"]
    flood_grouped = flood.groupby("churn_pct").agg(
        mean=("success_rate", "mean"),
        std=("success_rate", "std")
    ).reset_index()

    ax.errorbar(kad_grouped["churn_pct"], kad_grouped["mean"],
                yerr=kad_grouped["std"], marker="o", label="Kademlia k=20", capsize=5)
    ax.errorbar(flood_grouped["churn_pct"], flood_grouped["mean"],
                yerr=flood_grouped["std"], marker="s", label="Flooding TTL=7", capsize=5)

    ax.set_xlabel("% Churn")
    ax.set_ylabel("Tasa de éxito")
    ax.set_title("Kademlia con replicación k=20 vs Flooding Gnutella")
    ax.legend()
    ax.set_xticks([2, 10])
    plt.tight_layout()
    plt.savefig("results/03_kademlia_vs_flooding.png", dpi=150)
    plt.close()
    print("✓ Gráfico 3: results/03_kademlia_vs_flooding.png")

# ============================================================
# GRÁFICO 4 (NUEVO): Tasa de éxito vs N desglosado por churn
# ============================================================
def plot_success_vs_n_by_churn(df: pd.DataFrame):
    """
    Gráfico desglosado que muestra la 'cruzada' donde Kademlia pierde contra flooding.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for idx, churn in enumerate([2.0, 10.0]):
        ax = axes[idx]
        
        # Kademlia con replicación
        kad_rep = df[(df["mode"] == "kademlia") & (df["replication"] == True) & (df["churn_pct"] == churn)]
        kad_rep_grouped = kad_rep.groupby("n").agg(
            mean=("success_rate", "mean"),
            std=("success_rate", "std")
        ).reset_index()
        ax.errorbar(kad_rep_grouped["n"], kad_rep_grouped["mean"], 
                    yerr=kad_rep_grouped["std"], marker="o", label="Kademlia k=20", capsize=4)
        
        # Kademlia sin replicación
        kad_no = df[(df["mode"] == "kademlia") & (df["replication"] == False) & (df["churn_pct"] == churn)]
        kad_no_grouped = kad_no.groupby("n").agg(
            mean=("success_rate", "mean"),
            std=("success_rate", "std")
        ).reset_index()
        ax.errorbar(kad_no_grouped["n"], kad_no_grouped["mean"], 
                    yerr=kad_no_grouped["std"], marker="^", label="Kademlia k=1", capsize=4)
        
        # Flooding
        flood = df[(df["mode"] == "flooding") & (df["churn_pct"] == churn)]
        flood_grouped = flood.groupby("n").agg(
            mean=("success_rate", "mean"),
            std=("success_rate", "std")
        ).reset_index()
        ax.errorbar(flood_grouped["n"], flood_grouped["mean"], 
                    yerr=flood_grouped["std"], marker="s", label="Flooding", capsize=4)
        
        ax.set_xlabel("N (nodos)")
        ax.set_ylabel("Tasa de éxito")
        ax.set_title(f"Churn {int(churn)}%: Tasa de éxito vs N")
        ax.legend()
        ax.set_xticks([1000, 5000, 10000, 25000, 50000])
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("results/04_success_vs_n_by_churn.png", dpi=150)
    plt.close()
    print("✓ Gráfico 4: results/04_success_vs_n_by_churn.png")

# ============================================================
# TEST ESTADÍSTICO
# ============================================================
def statistical_test(df: pd.DataFrame):
    print("\n=== TEST DE MANN-WHITNEY U POR (N, CHURN) ===")
    kademlia_df = df[df["mode"] == "kademlia"].copy()
    results = []
    for n in sorted(kademlia_df["n"].unique()):
        for churn in sorted(kademlia_df["churn_pct"].unique()):
            with_rep = kademlia_df[
                (kademlia_df["n"] == n) &
                (kademlia_df["churn_pct"] == churn) &
                (kademlia_df["replication"] == True)
            ]["success_rate"].values
            without_rep = kademlia_df[
                (kademlia_df["n"] == n) &
                (kademlia_df["churn_pct"] == churn) &
                (kademlia_df["replication"] == False)
            ]["success_rate"].values
            if len(with_rep) < 2 or len(without_rep) < 2:
                continue
            stat, p_value = stats.mannwhitneyu(with_rep, without_rep, alternative='greater')
            results.append({
                'N': n, 'churn_pct': churn, 'p_value': p_value,
                'significant': p_value < 0.05
            })
            status = "SIGNIFICATIVO" if p_value < 0.05 else "no sig."
            print(f"  N={n:6d}, churn={churn:4.1f}%: p={p_value:.4f} [{status}]")
    pd.DataFrame(results).to_csv("results/statistical_test.csv", index=False)

# ============================================================
# TABLA DE VALIDACIÓN Tcs/Tp2p
# ============================================================
def validation_table(df: pd.DataFrame):
    print("\n=== TABLA DE VALIDACIÓN Tcs/Tp2p vs SIMULACIÓN ===")
    print("ACLARACIÓN: STORE utiliza conocimiento global de la red para colocar las claves.")
    print("El costo medido corresponde a las búsquedas (FIND_VALUE), no al mantenimiento.\n")
    print(f"{'N':>8} | {'Tcs teórico':>12} | {'Saltos simulados (2%)':>20} | {'Saltos simulados (10%)':>20}")
    print("-" * 70)
    kad_rep = df[(df["mode"] == "kademlia") & (df["replication"] == True)]
    kad_rep_grouped = kad_rep.groupby(["n", "churn_pct"]).agg(
        avg_hops=("avg_hops", "mean")
    ).reset_index()
    for n in sorted(kad_rep["n"].unique()):
        tcs = np.log2(n) / np.log2(ALPHA)
        hops_2 = kad_rep_grouped[
            (kad_rep_grouped["n"] == n) & (kad_rep_grouped["churn_pct"] == 2.0)
        ]["avg_hops"].values[0] if len(kad_rep_grouped[
            (kad_rep_grouped["n"] == n) & (kad_rep_grouped["churn_pct"] == 2.0)
        ]) > 0 else 0
        hops_10 = kad_rep_grouped[
            (kad_rep_grouped["n"] == n) & (kad_rep_grouped["churn_pct"] == 10.0)
        ]["avg_hops"].values[0] if len(kad_rep_grouped[
            (kad_rep_grouped["n"] == n) & (kad_rep_grouped["churn_pct"] == 10.0)
        ]) > 0 else 0
        print(f"{n:8d} | {tcs:12.2f} | {hops_2:20.2f} | {hops_10:20.2f}")

# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/results_completos.csv")
    args = parser.parse_args()
    if not os.path.exists(args.input):
        print(f"Error: {args.input} no encontrado")
        return
    df = pd.read_csv(args.input)
    print(f"Leídos {len(df)} registros")
    plot_success_vs_churn(df)
    plot_messages_vs_n_loglog(df)
    plot_kademlia_vs_flooding(df)
    plot_success_vs_n_by_churn(df)  # NUEVO
    statistical_test(df)
    validation_table(df)
    print("\n✓ Análisis completo.")

if __name__ == "__main__":
    main()
