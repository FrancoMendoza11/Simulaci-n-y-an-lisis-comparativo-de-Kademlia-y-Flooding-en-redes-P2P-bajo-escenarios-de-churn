"""
Análisis de resultados: gráficos + test estadístico + tabla Tcs/Tp2p.

Correcciones según feedback del profesor:
  1. Filtros correctos: gráfico de Kademlia sin replicación NO incluye flooding
  2. Análisis estadístico por (N, churn) separado
  3. Comparación de modelos: log vs lineal vs potencia
  4. Unificación del criterio de mensajes entre arquitecturas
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

    # CORRECCIÓN 1: filtrar solo Kademlia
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

    # CORRECCIÓN 3: ajuste de modelos para Kademlia
    n_kad = kad_grouped["n"].values
    m_kad = kad_grouped["mean"].values

    log_n = np.log(n_kad)
    coef_log = np.polyfit(log_n, m_kad, 1)
    m_log_fit = np.polyval(coef_log, log_n)
    ss_res_log = np.sum((m_kad - m_log_fit) ** 2)
    ss_tot_log = np.sum((m_kad - np.mean(m_kad)) ** 2)
    r2_log = 1 - ss_res_log / ss_tot_log if ss_tot_log > 0 else 0

    coef_pow = np.polyfit(log_n, np.log(m_kad), 1)
    m_pow_fit = np.exp(np.polyval(coef_pow, log_n))
    ss_res_pow = np.sum((m_kad - m_pow_fit) ** 2)
    ss_tot_pow = np.sum((m_kad - np.mean(m_kad)) ** 2)
    r2_pow = 1 - ss_res_pow / ss_tot_pow if ss_tot_pow > 0 else 0

    ax.plot(n_kad, m_log_fit, '--', label=f"Kademlia fit log: R²={r2_log:.3f}")
    ax.plot(n_kad, m_pow_fit, ':', label=f"Kademlia fit pot: O(N^{coef_pow[0]:.2f}), R²={r2_pow:.3f}")

    n_flood = flood_grouped["n"].values
    m_flood = flood_grouped["mean"].values
    coef_flood = np.polyfit(n_flood, m_flood, 1)
    m_flood_fit = np.polyval(coef_flood, n_flood)
    ss_res_flood = np.sum((m_flood - m_flood_fit) ** 2)
    ss_tot_flood = np.sum((m_flood - np.mean(m_flood)) ** 2)
    r2_flood = 1 - ss_res_flood / ss_tot_flood if ss_tot_flood > 0 else 0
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

    print("\n=== COMPARACIÓN DE MODELOS DE COMPLEJIDAD ===")
    print(f"Kademlia:")
    print(f"  Modelo logarítmico (a*log(N)+b): R² = {r2_log:.4f}")
    print(f"  Modelo potencia (a*N^b):         R² = {r2_pow:.4f}, exponente b = {coef_pow[0]:.3f}")
    print(f"Flooding:")
    print(f"  Modelo lineal (a*N+b):           R² = {r2_flood:.4f}")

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
# TEST ESTADÍSTICO (CORRECCIÓN 2)
# ============================================================
def statistical_test(df: pd.DataFrame):
    print("\n=== TEST DE MANN-WHITNEY U POR (N, CHURN) ===")
    print("H0: la distribución de success_rate con replicación es igual")
    print("    a la distribución sin replicación.")
    print("H1: la distribución con replicación es mayor (alternative='greater').")
    print()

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
                print(f"  N={n}, churn={churn}%: muestras insuficientes")
                continue

            stat, p_value = stats.mannwhitneyu(with_rep, without_rep,
                                                alternative='greater')
            significant = p_value < 0.05
            results.append({
                'N': n,
                'churn_pct': churn,
                'mean_with_rep': with_rep.mean(),
                'mean_without_rep': without_rep.mean(),
                'difference': with_rep.mean() - without_rep.mean(),
                'p_value': p_value,
                'significant': significant,
            })
            status = "SIGNIFICATIVO" if significant else "no significativo"
            print(f"  N={n:6d}, churn={churn:4.1f}%: "
                  f"con_rep={with_rep.mean():.3f}, "
                  f"sin_rep={without_rep.mean():.3f}, "
                  f"diff={with_rep.mean() - without_rep.mean():+.3f}, "
                  f"p={p_value:.4f} [{status}]")

    results_df = pd.DataFrame(results)
    results_df.to_csv("results/statistical_test.csv", index=False)
    print(f"\n✓ Resultados guardados en results/statistical_test.csv")

    n_significant = results_df["significant"].sum() if len(results_df) > 0 else 0
    n_total = len(results_df)
    print(f"\nResumen: {n_significant}/{n_total} contrastes significativos (p < 0.05)")

# ============================================================
# TABLA DE VALIDACIÓN Tcs/Tp2p
# ============================================================
def validation_table(df: pd.DataFrame):
    print("\n=== TABLA DE VALIDACIÓN Tcs/Tp2p vs SIMULACIÓN ===")
    print(f"Fórmula Tcs (apunte U9): Tcs = log₂(N) / log₂(α), con α={ALPHA}")
    print()
    print("ACLARACIÓN: STORE utiliza conocimiento global de la red para")
    print("colocar las claves. El costo medido corresponde a las búsquedas")
    print("(FIND_VALUE), no al mantenimiento completo del sistema.")
    print()
    print(f"{'N':>8} | {'Tcs teórico':>12} | {'Saltos simulados':>18} | {'Error %':>10} | Interpretación")
    print("-" * 90)

    kad_rep = df[(df["mode"] == "kademlia") & (df["replication"] == True)]
    kad_rep_grouped = kad_rep.groupby(["n", "churn_pct"]).agg(
        avg_hops=("avg_hops", "mean")
    ).reset_index()

    for n in sorted(kad_rep["n"].unique()):
        tcs = np.log2(n) / np.log2(ALPHA)
        for churn in sorted(kad_rep["churn_pct"].unique()):
            row = kad_rep_grouped[
                (kad_rep_grouped["n"] == n) &
                (kad_rep_grouped["churn_pct"] == churn)
            ]
            if len(row) == 0:
                continue
            hops_sim = row["avg_hops"].values[0]
            error = abs(hops_sim - tcs) / tcs * 100 if tcs > 0 else 0

            if hops_sim < tcs:
                interp = "Lookup encuentra antes (replicación + aprendizaje mutuo)"
            elif hops_sim <= tcs * 1.5:
                interp = "Consistente con O(log N)"
            else:
                interp = "Degradación por churn alto"

            print(f"{n:8d} | {tcs:12.2f} | {hops_sim:18.2f} | {error:9.1f}% | {interp}")

# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Análisis de resultados")
    parser.add_argument("--input", type=str, default="data/results_completos.csv")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: archivo {args.input} no encontrado")
        return

    df = pd.read_csv(args.input)
    print(f"Leídos {len(df)} registros de {args.input}")

    expected_cols = ["n", "mode", "churn_pct", "replication", "success_rate",
                     "avg_messages", "avg_hops", "avg_copies", "alive_frac"]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        print(f"Advertencia: columnas faltantes: {missing}")

    plot_success_vs_churn(df)
    plot_messages_vs_n_loglog(df)
    plot_kademlia_vs_flooding(df)
    statistical_test(df)
    validation_table(df)

    print("\n✓ Análisis completo. Ver carpeta results/")

if __name__ == "__main__":
    main()
