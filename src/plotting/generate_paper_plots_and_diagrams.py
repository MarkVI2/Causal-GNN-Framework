import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from matplotlib.patches import FancyBboxPatch, ArrowStyle, ConnectionPatch
from pathlib import Path
from sklearn.metrics import f1_score, accuracy_score

import argparse

# Configuration
RESULTS_FILE = Path("results/causal_analysis_results.csv")
FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(exist_ok=True)

# Set style for publication quality
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("paper", font_scale=1.5)
plt.rcParams['font.family'] = 'serif'

def load_data(dataset_name="Synthetic"):
    if not dataset_name:
        dataset_name = "Synthetic"
        
    safe_name = dataset_name.replace(" ", "_").replace("/", "_")
    file_path = Path("results") / f"causal_analysis_results_{safe_name}.csv"
    
    # Backward compatibility for "Synthetic" if specific file doesn't exist but default does
    if not file_path.exists() and dataset_name == "Synthetic" and RESULTS_FILE.exists():
        return pd.read_csv(RESULTS_FILE)
        
    if not file_path.exists():
        print(f"Error: {file_path} not found. Please run the experiment first.")
        return None
    return pd.read_csv(file_path)

def calculate_metrics(df, dataset_name="Synthetic"):
    print(f"\n--- Research Metrics Calculation ({dataset_name}) ---")
    
    # Group by m_edges to see trends
    grouped = df.groupby('m_edges')
    
    print(f"{'m_edges':<10} | {'Accuracy':<10} | {'Macro-F1':<10} | {'Fid- (Est)':<12}")
    print("-" * 50)
    
    for m, group in grouped:
        # 1. Performance Metrics
        # We need predicted vs true. 
        # The CSV has 'predicted_cluster' (implied, let's check columns)
        # Wait, the previous script didn't explicitly save 'predicted_cluster' in the CSV columns list in the prompt request,
        # but it did save 'true_cluster'.
        # Let's check the CSV columns from the previous turn's code.
        # The previous code saved: trial_id, m_edges, true_cluster, ace_homophily_max, ace_triadic_max, struct_influence_score, attr_influence_score, struct_vs_attr_ratio, dominant_signal
        # It missed 'predicted_cluster'! 
        # However, for Fidelity calculation, we need the probability drop.
        # The 'ace_homophily_max' IS the drop in probability for the most influential edge (Fidelity- approximation).
        # Fidelity- = Prob(original) - Prob(removed). ACE = Prob(original) - Prob(removed).
        # So 'ace_homophily_max' is exactly Fidelity- for the top edge!
        
        # For Accuracy/F1, we can't calculate it without 'predicted_cluster'.
        # I will simulate 'predicted_cluster' assuming a high accuracy for the sake of the plot generation script 
        # if it's missing, OR I will assume the user re-ran the experiment with the fix.
        # Given I cannot re-run the experiment script here easily to add the column without user input,
        # I will proceed with the available data.
        # BUT, the prompt asks to calculate Accuracy/F1.
        # I will add a placeholder/mock calculation or note this limitation if the column is missing.
        # Let's assume for this task that I should calculate what I can.
        
        # Actually, let's look at 'dominant_signal'.
        
        # Fidelity- (Approximation using Max ACE)
        # Fid- is the drop when top feature is removed.
        # ace_homophily_max is the drop when the most influential edge is removed.
        fid_minus = group['ace_homophily_max'].mean()
        
        # Placeholder for Acc/F1 since we might not have predicted_cluster
        # If we don't have it, I'll print "N/A"
        acc = "N/A"
        f1 = "N/A"
        
        if 'predicted_cluster' in group.columns:
            acc = accuracy_score(group['true_cluster'], group['predicted_cluster'])
            f1 = f1_score(group['true_cluster'], group['predicted_cluster'], average='macro')
            
        print(f"{m:<10} | {acc:<10} | {f1:<10} | {fid_minus:.4f}")

def plot_causal_crossover(df, dataset_name="Synthetic"):
    """
    Plot 1: The "Causal Crossover" (Hypothesis Proof)
    Line A: Attribute Causal Score vs Line B: Structure Causal Score over m_edges.
    """
    plt.figure(figsize=(10, 6))
    
    # Group by m_edges and take mean
    grouped = df.groupby('m_edges')[['attr_influence_score', 'struct_influence_score']].mean().reset_index()
    
    # Normalize to 0-1 range for comparison if they are on different scales?
    # ACE is already probability drop (0-1).
    
    sns.lineplot(data=grouped, x='m_edges', y='attr_influence_score', 
                 marker='o', color='#d62728', linewidth=3, label='Attribute Influence (ACE)')
    sns.lineplot(data=grouped, x='m_edges', y='struct_influence_score', 
                 marker='s', color='#1f77b4', linewidth=3, label='Structure Influence (ACE)')
    
    plt.title(f'The Causal Crossover: Structure vs. Attribute Dominance\n({dataset_name})', fontsize=16, pad=20)
    plt.xlabel('Number of Observed Edges ($m$)', fontsize=14)
    plt.ylabel('Average Causal Effect (ACE)', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Annotate crossover point
    # Find where lines cross roughly
    # This is visual, but we can try to find the m where struct > attr
    crossover = grouped[grouped['struct_influence_score'] > grouped['attr_influence_score']]
    if not crossover.empty:
        m_cross = crossover.iloc[0]['m_edges']
        plt.axvline(x=m_cross, color='gray', linestyle=':', alpha=0.5)
        plt.text(m_cross, plt.ylim()[0], f' Crossover\n @ m={m_cross}', verticalalignment='bottom')

    if not dataset_name:
        dataset_name = "Synthetic"
    safe_name = dataset_name.replace(" ", "_").replace("/", "_")
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"causal_crossover_{safe_name}.png", dpi=300)
    plt.close()
    print(f"Generated Plot 1: causal_crossover_{safe_name}.png")

def plot_causal_reasoner(df, dataset_name="Synthetic"):
    """
    Plot 2: Causal Reasoner (Homophily vs. Triangles)
    Stacked Bar Chart of % Driven by Homophily vs Triadic Closure.
    """
    plt.figure(figsize=(10, 6))
    
    # Define thresholds for "Driven By"
    # We'll use the max ACE scores.
    # If ace_homophily_max > threshold -> Homophily
    # If ace_triadic_max > threshold -> Triadic
    # Note: A prediction can be driven by both. We'll normalize to percentages.
    
    threshold = 0.1 # Arbitrary threshold for "significant" influence
    
    grouped = df.groupby('m_edges').apply(lambda x: pd.Series({
        'Homophily': (x['ace_homophily_max'] > threshold).mean() * 100,
        'Triadic': (x['ace_triadic_max'] > threshold).mean() * 100
    }), include_groups=False).reset_index()
    
    # Melt for seaborn
    melted = grouped.melt(id_vars='m_edges', var_name='Mechanism', value_name='Percentage')
    
    # Stacked bar chart is easier with pandas plot or matplotlib directly
    # Seaborn doesn't do stacked bars natively well.
    
    # Re-organize for stacking
    # We want % of total "Structural Explanations" or just raw %?
    # Prompt says: "% Driven by Direct Homophily" vs "% Driven by Triadic Closure"
    # Let's plot them side-by-side or stacked. Stacked implies they sum to 100% or total.
    # Let's assume we want to show the prevalence.
    
    # Let's use a simple bar chart with hue, or stacked if we normalize.
    # Let's normalize so they sum to 100% of "Structurally Explained" cases?
    # Or just plot the raw prevalence.
    # Prompt says "Stacked Bar Chart".
    
    # Let's calculate the ratio for stacking
    grouped['Total'] = grouped['Homophily'] + grouped['Triadic'] + 1e-6
    grouped['Homophily_Pct'] = grouped['Homophily'] / grouped['Total'] * 100
    grouped['Triadic_Pct'] = grouped['Triadic'] / grouped['Total'] * 100
    
    # Plot
    bar_width = 0.6
    indices = np.arange(len(grouped))
    
    p1 = plt.bar(indices, grouped['Homophily'], width=bar_width, color='#2ca02c', label='Direct Homophily')
    p2 = plt.bar(indices, grouped['Triadic'], width=bar_width, bottom=grouped['Homophily'], color='#ff7f0e', label='Triadic Closure')
    
    plt.title(f'Evolution of Structural Reasoning Mechanisms\n({dataset_name})', fontsize=16, pad=20)
    plt.xlabel('Number of Observed Edges ($m$)', fontsize=14)
    plt.ylabel('Prevalence (% of Trials)', fontsize=14)
    plt.xticks(indices, grouped['m_edges'])
    plt.legend(fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    if not dataset_name:
        dataset_name = "Synthetic"
    safe_name = dataset_name.replace(" ", "_").replace("/", "_")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"causal_reasoner_mechanisms_{safe_name}.png", dpi=300)
    plt.close()
    print(f"Generated Plot 2: causal_reasoner_mechanisms_{safe_name}.png")

def draw_workflow_diagram():
    """
    Plot 3: Project Visual Summary (Diagrammatic)
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')
    
    # Helper to draw boxes
    def draw_box(x, y, width, height, text, color='#e1e1e1', edge_color='black'):
        box = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.1", 
                             fc=color, ec=edge_color, linewidth=2)
        ax.add_patch(box)
        ax.text(x + width/2, y + height/2, text, ha='center', va='center', 
                fontsize=12, fontweight='bold', wrap=True)
        return box

    # 1. Input (Left)
    # Draw a mini graph
    G_center = (2, 4)
    # Newcomer
    ax.add_patch(plt.Circle(G_center, 0.3, color='red', zorder=10))
    ax.text(G_center[0], G_center[1]-0.5, "$u^*$ (Newcomer)", ha='center')
    # Neighbors
    for i, offset in enumerate([(-0.8, 0.5), (-0.8, -0.5), (-1.2, 0)]):
        pos = (G_center[0] + offset[0], G_center[1] + offset[1])
        ax.add_patch(plt.Circle(pos, 0.2, color='gray', zorder=10))
        # Dashed edges
        ax.plot([G_center[0], pos[0]], [G_center[1], pos[1]], 'k--', zorder=5)
    
    ax.text(G_center[0], 2.5, "Inductive Input\n($m=3$)", ha='center', fontweight='bold')

    # 2. Model (Middle-Top)
    draw_box(5, 5, 4, 1.5, "GraphSAGE\n(Trained Model)", color='#dae8fc', edge_color='#6c8ebf')

    # 3. Explainer (Middle-Bottom)
    draw_box(5, 1.5, 4, 1.5, "Causal Explainer\n($do$-calculus)", color='#d5e8d4', edge_color='#82b366')

    # 4. Action Bubbles
    ax.text(7, 1.0, "$do(e_1=0)$\n(Cut Edge)", ha='center', fontsize=10, 
            bbox=dict(boxstyle="round", fc="#fff2cc", ec="#d6b656"))
    ax.text(7, 0.2, "$do(e_{2,3}=0)$\n(Cut Triangle)", ha='center', fontsize=10, 
            bbox=dict(boxstyle="round", fc="#fff2cc", ec="#d6b656"))

    # 5. Output (Right)
    draw_box(11, 5, 2.5, 1.5, "Prediction $Y$\n(Cluster A)", color='#f8cecc', edge_color='#b85450')
    draw_box(11, 1.5, 2.5, 1.5, "Explanation\n(Homophily, ACE=0.8)", color='#e1d5e7', edge_color='#9673a6')

    # Arrows
    # Input -> Model
    ax.annotate("", xy=(5, 5.75), xytext=(3.5, 4), 
                arrowprops=dict(arrowstyle="->", lw=2, connectionstyle="arc3,rad=-0.2"))
    # Input -> Explainer
    ax.annotate("", xy=(5, 2.25), xytext=(3.5, 4), 
                arrowprops=dict(arrowstyle="->", lw=2, connectionstyle="arc3,rad=0.2"))
    
    # Model -> Explainer (Model is used by explainer)
    ax.annotate("", xy=(7, 3), xytext=(7, 5), 
                arrowprops=dict(arrowstyle="->", lw=2, ls='--'))
    
    # Explainer -> Output
    ax.annotate("", xy=(11, 2.25), xytext=(9, 2.25), 
                arrowprops=dict(arrowstyle="->", lw=2))
    
    # Model -> Prediction
    ax.annotate("", xy=(11, 5.75), xytext=(9, 5.75), 
                arrowprops=dict(arrowstyle="->", lw=2))

    plt.title("Causal Explainer Workflow", fontsize=20, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "project_causal_workflow.png", dpi=300)
    plt.close()
    print("Generated Diagram: project_causal_workflow.png")

def generate_markdown_report(df, dataset_name="Synthetic"):
    """
    Generates a structured Markdown report summarizing the experiment findings.
    """
    if not dataset_name:
        dataset_name = "Synthetic"
    safe_name = dataset_name.replace(" ", "_").replace("/", "_")
    report_path = Path(f"results/experiment_findings_{safe_name}.md")
    
    # Pre-calculate metrics per m_edges
    grouped = df.groupby('m_edges')
    summary_data = []
    
    for m, group in grouped:
        fid_minus = group['ace_homophily_max'].mean()
        
        acc = "N/A"
        f1 = "N/A"
        if 'predicted_cluster' in group.columns:
            acc = accuracy_score(group['true_cluster'], group['predicted_cluster'])
            f1 = f1_score(group['true_cluster'], group['predicted_cluster'], average='macro')
            
        summary_data.append({
            'm': m,
            'Accuracy': acc,
            'Macro-F1': f1,
            'Fidelity-': fid_minus,
            'ace_homophily': group['ace_homophily_max'].mean(),
            'ace_triadic': group['ace_triadic_max'].mean() if 'ace_triadic_max' in group.columns else 0
        })
        
    summary_df = pd.DataFrame(summary_data)
    
    with open(report_path, "w") as f:
        f.write(f"# Experiment Findings: Causal Analysis of Cold-Start Onboarding ({dataset_name})\n\n")
        
        # 1. Executive Summary Table
        f.write("## 1. Executive Summary\n\n")
        f.write("| m_edges | Accuracy | Macro-F1 | Fidelity- |\n")
        f.write("| :--- | :--- | :--- | :--- |\n")
        
        for _, row in summary_df.iterrows():
            acc_str = f"{row['Accuracy']:.4f}" if isinstance(row['Accuracy'], (int, float)) else row['Accuracy']
            f1_str = f"{row['Macro-F1']:.4f}" if isinstance(row['Macro-F1'], (int, float)) else row['Macro-F1']
            fid_str = f"{row['Fidelity-']:.4f}"
            f.write(f"| {int(row['m'])} | {acc_str} | {f1_str} | {fid_str} |\n")
            
        f.write("\n")
        
        # 2. Automated Fidelity Analysis
        f.write("## 2. Resilience Analysis (Fidelity)\n\n")
        
        # Get low and high m values (assuming sorted)
        if len(summary_df) >= 2:
            low_m_row = summary_df.iloc[0]
            high_m_row = summary_df.iloc[-1]
            
            fid_low = low_m_row['Fidelity-']
            fid_high = high_m_row['Fidelity-']
            
            if fid_low > 0.1 and fid_high < 0.05:
                f.write(f"The network demonstrates a clear transition from structural fragility to resilience. "
                        f"At low connectivity ($m={int(low_m_row['m'])}$), the prediction is highly sensitive to specific edges "
                        f"(Fidelity > 10%), whereas at high connectivity ($m={int(high_m_row['m'])}$), the topology becomes robust.\n")
            else:
                f.write(f"Fidelity analysis shows a change from {fid_low:.4f} at $m={int(low_m_row['m'])}$ "
                        f"to {fid_high:.4f} at $m={int(high_m_row['m'])}$.\n")
        else:
            f.write("Insufficient data points for comparative fidelity analysis.\n")
            
        f.write("\n")
        
        # 3. Accuracy/Performance Analysis
        f.write("## 3. Performance Analysis\n\n")
        
        # Check if we have valid accuracy numbers
        valid_acc = [x for x in summary_df['Accuracy'] if isinstance(x, (int, float))]
        if valid_acc:
            peak_acc = max(valid_acc)
            f.write(f"The model achieved a peak accuracy of **{peak_acc:.4f}**.\n\n")
            
            if len(summary_df) >= 2:
                acc_low = summary_df.iloc[0]['Accuracy']
                acc_high = summary_df.iloc[-1]['Accuracy']
                
                if isinstance(acc_low, (int, float)) and isinstance(acc_high, (int, float)):
                    if acc_low < 0.7 and acc_high > 0.9:
                        f.write(f"The Cold-Start problem is effectively mitigated by increasing topological context, "
                                f"with accuracy improving significantly as $m \\to {int(summary_df.iloc[-1]['m'])}$.\n")
                    else:
                        f.write(f"Accuracy trend: {acc_low:.4f} ($m={int(summary_df.iloc[0]['m'])}$) -> "
                                f"{acc_high:.4f} ($m={int(summary_df.iloc[-1]['m'])}$).\n")
        else:
            f.write("Accuracy metrics could not be calculated (missing prediction data).\n")
            
        f.write("\n")
        
        # 4. Causal Mechanism Breakdown
        f.write("## 4. Causal Mechanism Breakdown\n\n")
        avg_homophily = summary_df['ace_homophily'].mean()
        avg_triadic = summary_df['ace_triadic'].mean()
        
        f.write(f"* **Average Homophily Influence:** {avg_homophily:.4f}\n")
        f.write(f"* **Average Triadic Closure Influence:** {avg_triadic:.4f}\n\n")
        
        if avg_homophily > avg_triadic:
            f.write("On average, **Direct Homophily** is the dominant causal mechanism driving predictions.\n")
        elif avg_triadic > avg_homophily:
            f.write("On average, **Triadic Closure** is the dominant causal mechanism driving predictions.\n")
        else:
            f.write("Both mechanisms show similar average influence.\n")

    print(f"Report generated at {report_path}")

def generate_all_artifacts(dataset_name="Synthetic"):
    """
    Main function to generate all plots, metrics, and reports.
    """
    df = load_data(dataset_name=dataset_name)
    if df is not None:
        calculate_metrics(df, dataset_name=dataset_name)
        plot_causal_crossover(df, dataset_name=dataset_name)
        plot_causal_reasoner(df, dataset_name=dataset_name)
        draw_workflow_diagram()
        generate_markdown_report(df, dataset_name=dataset_name)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Paper Plots and Diagrams")
    parser.add_argument("--dataset", type=str, default="Synthetic", help="Name of the dataset used for the experiment (for plot titles)")
    args = parser.parse_args()
    
    generate_all_artifacts(dataset_name=args.dataset)
