"""
YouTube Network Analysis Dashboard
====================================
A Streamlit-based interactive dashboard for network analysis.
Covers Q1 (Graph Metrics) and Q2 (Community Detection via Girvan-Newman).
"""

import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import pandas as pd
import numpy as np
import io
from itertools import islice
from networkx.algorithms.community.centrality import girvan_newman

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="YouTube Network Analyser",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# GLOBAL CSS  (dark-terminal aesthetic)
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

/* ── Root palette ── */
:root {
    --bg:        #0d0f14;
    --surface:   #141720;
    --border:    #242835;
    --accent:    #00e5ff;
    --accent2:   #ff4081;
    --green:     #00e676;
    --text:      #e8ecf0;
    --muted:     #7a8194;
    --card-bg:   #181b24;
}

/* ── Base ── */
html, body, [class*="css"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif;
}

/* ── Hide default Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] * {
    color: var(--text) !important;
}

/* ── Metric cards ── */
div[data-testid="metric-container"] {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 8px;
    padding: 12px 16px;
}
div[data-testid="metric-container"] label {
    color: var(--muted) !important;
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: var(--accent) !important;
    font-family: 'Space Mono', monospace;
    font-size: 28px;
}

/* ── Buttons ── */
.stButton > button {
    background: transparent;
    border: 1px solid var(--accent);
    color: var(--accent);
    font-family: 'Space Mono', monospace;
    font-size: 13px;
    letter-spacing: 0.06em;
    padding: 10px 26px;
    border-radius: 4px;
    transition: all 0.2s ease;
}
.stButton > button:hover {
    background: var(--accent);
    color: var(--bg);
}

/* ── Expander ── */
details {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 4px 12px;
}

/* ── Selectbox / slider labels ── */
.stSelectbox label, .stSlider label, .stFileUploader label {
    color: var(--muted) !important;
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; }

/* ── Info / warning boxes ── */
.stAlert { border-radius: 6px; }

/* ── Section title helper ── */
.section-title {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 6px;
}

/* ── Big page header ── */
.page-header {
    font-family: 'Space Mono', monospace;
    font-size: 28px;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.5px;
    line-height: 1.2;
}
.page-header span { color: var(--accent); }

.tag {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--accent2);
    border: 1px solid var(--accent2);
    border-radius: 3px;
    padding: 2px 8px;
    margin-bottom: 16px;
}

.info-box {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-left: 3px solid var(--green);
    border-radius: 6px;
    padding: 14px 18px;
    font-size: 14px;
    line-height: 1.6;
    color: var(--muted);
    margin-top: 10px;
    margin-bottom: 10px;
}
.info-box strong { color: var(--text); }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

PALETTE = [
    "#00e5ff", "#ff4081", "#00e676", "#ffea00", "#ff6d00",
    "#d500f9", "#76ff03", "#ff1744", "#00b0ff", "#f50057",
    "#69f0ae", "#ffd740", "#40c4ff", "#ea80fc", "#b2ff59",
]

def build_graph(df: pd.DataFrame) -> nx.DiGraph:
    """Construct a directed graph from an edge-list DataFrame."""
    G = nx.DiGraph()
    for _, row in df.iterrows():
        G.add_edge(str(row["source"]).strip(), str(row["target"]).strip())
    return G


def draw_graph_basic(G: nx.DiGraph, title: str = "Network Graph"):
    """Draw basic directed graph with a dark theme."""
    fig, ax = plt.subplots(figsize=(10, 7), facecolor="#0d0f14")
    ax.set_facecolor("#0d0f14")

    pos = nx.spring_layout(G, seed=42, k=1.5 / max(1, np.sqrt(G.number_of_nodes())))
    degrees = dict(G.degree())
    node_sizes = [300 + degrees[n] * 120 for n in G.nodes()]

    nx.draw_networkx_edges(G, pos, ax=ax, arrows=True,
                           arrowstyle="-|>", arrowsize=14,
                           edge_color="#2a3045", width=1.2,
                           connectionstyle="arc3,rad=0.08")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes,
                           node_color="#00e5ff", alpha=0.9, linewidths=0.5,
                           edgecolors="#0d0f14")
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8,
                            font_color="#0d0f14", font_weight="bold")

    ax.set_title(title, fontfamily="monospace", fontsize=13,
                 color="#e8ecf0", pad=14)
    ax.axis("off")
    plt.tight_layout()
    return fig


def draw_community_graph(G: nx.DiGraph, communities: list, title: str):
    """Draw graph with community-coloured nodes."""
    fig, ax = plt.subplots(figsize=(10, 7), facecolor="#0d0f14")
    ax.set_facecolor("#0d0f14")

    pos = nx.spring_layout(G, seed=42, k=1.5 / max(1, np.sqrt(G.number_of_nodes())))

    node_color_map = {}
    for idx, comm in enumerate(communities):
        for node in comm:
            node_color_map[node] = PALETTE[idx % len(PALETTE)]

    colors = [node_color_map.get(n, "#aaaaaa") for n in G.nodes()]
    degrees = dict(G.degree())
    node_sizes = [300 + degrees[n] * 120 for n in G.nodes()]

    nx.draw_networkx_edges(G, pos, ax=ax, arrows=True,
                           arrowstyle="-|>", arrowsize=14,
                           edge_color="#2a3045", width=1.2,
                           connectionstyle="arc3,rad=0.08")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes,
                           node_color=colors, alpha=0.92, linewidths=0.5,
                           edgecolors="#0d0f14")
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8,
                            font_color="#0d0f14", font_weight="bold")

    patches = [mpatches.Patch(color=PALETTE[i % len(PALETTE)],
                               label=f"Community {i+1} ({len(c)} nodes)")
               for i, c in enumerate(communities)]
    ax.legend(handles=patches, loc="upper left", framealpha=0.15,
              labelcolor="white", facecolor="#141720",
              edgecolor="#242835", fontsize=9)

    ax.set_title(title, fontfamily="monospace", fontsize=13,
                 color="#e8ecf0", pad=14)
    ax.axis("off")
    plt.tight_layout()
    return fig


def get_girvan_newman_communities(G: nx.Graph, k: int):
    """Return the partition at level k using Girvan-Newman."""
    undirected = G.to_undirected()
    comp = girvan_newman(undirected)
    # Advance iterator to the desired number of communities
    limited = islice(comp, k - 1)
    result = None
    for result in limited:
        pass
    # If k=1 or iterator exhausted before k, fall back
    if result is None:
        return [set(undirected.nodes())]
    return [set(c) for c in result]


def sample_edge_list() -> pd.DataFrame:
    """Return a built-in sample 15-node YouTube-style edge list."""
    edges = [
        ("TechReviews", "GadgetWorld"),
        ("TechReviews", "AIExplained"),
        ("GadgetWorld", "TechReviews"),
        ("GadgetWorld", "UnboxKing"),
        ("AIExplained", "TechReviews"),
        ("AIExplained", "DataSciHub"),
        ("DataSciHub", "AIExplained"),
        ("DataSciHub", "PythonPro"),
        ("PythonPro", "DataSciHub"),
        ("PythonPro", "CodeCraft"),
        ("CodeCraft", "PythonPro"),
        ("CodeCraft", "DevTips"),
        ("DevTips", "CodeCraft"),
        ("DevTips", "WebWizard"),
        ("WebWizard", "DevTips"),
        ("WebWizard", "DesignLab"),
        ("DesignLab", "WebWizard"),
        ("DesignLab", "PixelPerfect"),
        ("PixelPerfect", "DesignLab"),
        ("PixelPerfect", "CreativeHub"),
        ("CreativeHub", "PixelPerfect"),
        ("CreativeHub", "FilmFreaks"),
        ("FilmFreaks", "CreativeHub"),
        ("FilmFreaks", "CinemaScope"),
        ("CinemaScope", "FilmFreaks"),
        ("CinemaScope", "TechReviews"),
        ("UnboxKing", "GadgetWorld"),
        ("UnboxKing", "TechReviews"),
        ("AIExplained", "PythonPro"),
        ("DesignLab", "CreativeHub"),
    ]
    return pd.DataFrame(edges, columns=["source", "target"])


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:18px 0 8px 0;'>
        <div style='font-family:Space Mono,monospace;font-size:10px;
                    letter-spacing:.15em;text-transform:uppercase;color:#7a8194;
                    margin-bottom:4px;'>Navigation</div>
        <div style='font-family:Space Mono,monospace;font-size:18px;
                    font-weight:700;color:#e8ecf0;line-height:1.3;'>
            YouTube<br/><span style='color:#00e5ff;'>Network</span><br/>Analyser
        </div>
    </div>
    <hr style='border-color:#242835;margin:10px 0 18px 0;'/>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Select Module",
        ["Q1 · Graph Metrics", "Q2 · Community Detection"],
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border-color:#242835;margin:18px 0;'/>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-family:Space Mono,monospace;font-size:10px;
                letter-spacing:.1em;text-transform:uppercase;color:#7a8194;'>
        Dataset
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload CSV (source, target)",
        type=["csv"],
        help="CSV must have columns named 'source' and 'target'.",
    )

    use_sample = st.checkbox("Use built-in sample dataset", value=True)

    st.markdown("<hr style='border-color:#242835;margin:18px 0;'/>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-family:Space Mono,monospace;font-size:9px;
                color:#3d4459;letter-spacing:.08em;'>
        NETWORK ANALYSIS ASSIGNMENT<br/>
        Built with NetworkX + Streamlit
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
df_edges = None
if uploaded_file is not None:
    try:
        df_edges = pd.read_csv(uploaded_file)
        df_edges.columns = [c.lower().strip() for c in df_edges.columns]
        if "source" not in df_edges.columns or "target" not in df_edges.columns:
            st.sidebar.error("CSV must contain 'source' and 'target' columns.")
            df_edges = None
    except Exception as e:
        st.sidebar.error(f"Error reading file: {e}")
elif use_sample:
    df_edges = sample_edge_list()

G = build_graph(df_edges) if df_edges is not None else None


# ─────────────────────────────────────────────
# ══════════  Q1 · GRAPH METRICS  ══════════
# ─────────────────────────────────────────────
if page == "Q1 · Graph Metrics":

    st.markdown("""
    <div class='page-header'>Graph <span>Metrics</span></div>
    <div class='tag'>Q1 · Structural Analysis</div>
    <p style='color:#7a8194;font-size:14px;max-width:680px;line-height:1.7;margin-bottom:24px;'>
        Load an edge-list dataset, construct a directed graph, and compute key structural
        metrics including <strong style='color:#e8ecf0;'>Clustering Coefficient</strong>
        and <strong style='color:#e8ecf0;'>Graph Density</strong>.
    </p>
    """, unsafe_allow_html=True)

    if G is None:
        st.info("📂 Upload a CSV file or enable the sample dataset in the sidebar to begin.")
        st.stop()

    # ── Dataset preview ──────────────────────
    with st.expander("▸  Dataset Preview", expanded=False):
        st.dataframe(df_edges, use_container_width=True, height=200)
        st.caption(f"{len(df_edges)} edges loaded · "
                   f"{df_edges['source'].nunique()} unique sources · "
                   f"{df_edges['target'].nunique()} unique targets")

    st.markdown("<hr style='border-color:#242835;margin:18px 0;'/>", unsafe_allow_html=True)

    # ── Run button ───────────────────────────
    run_q1 = st.button("⟳  Run Q1 Analysis", key="run_q1")

    if run_q1 or True:   # auto-run on data load

        # ── Metrics ──────────────────────────
        num_nodes       = G.number_of_nodes()
        num_edges       = G.number_of_edges()
        density         = nx.density(G)
        avg_clustering  = nx.average_clustering(G)           # treats DiGraph as undirected for clustering
        is_weakly_conn  = nx.is_weakly_connected(G)
        num_scc         = nx.number_strongly_connected_components(G)
        num_wcc         = nx.number_weakly_connected_components(G)

        # ── Top-level metrics row ─────────────
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Nodes",               num_nodes)
        c2.metric("Edges",               num_edges)
        c3.metric("Graph Density",        f"{density:.4f}")
        c4.metric("Avg Clustering Coeff", f"{avg_clustering:.4f}")

        c5, c6, c7 = st.columns(3)
        c5.metric("Weakly Connected?",   "Yes" if is_weakly_conn else "No")
        c6.metric("Strongly Connected Components", num_scc)
        c7.metric("Weakly Connected Components",   num_wcc)

        # ── Explanations ─────────────────────
        st.markdown("""
        <div class='info-box'>
            <strong>📐 Graph Density</strong> measures how many edges exist compared to the
            maximum possible edges in the graph.
            A value of <em>0</em> means no connections at all, while <em>1</em> means every
            node is connected to every other node.
            In YouTube networks, low density is normal — most channels connect to only a
            small subset of others.
        </div>
        <div class='info-box'>
            <strong>🔗 Clustering Coefficient</strong> quantifies how likely it is that the
            neighbours of a node are also connected to each other — i.e., it measures
            <em>triadic closure</em>.
            A high value suggests tight-knit clusters (e.g., a niche community of channels
            that all cross-promote each other).
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<hr style='border-color:#242835;margin:18px 0;'/>", unsafe_allow_html=True)

        # ── Per-node metrics table ─────────────
        st.markdown("<div class='section-title'>Per-Node Metrics</div>", unsafe_allow_html=True)

        in_deg  = dict(G.in_degree())
        out_deg = dict(G.out_degree())
        local_cc = nx.clustering(G.to_undirected())
        betw    = nx.betweenness_centrality(G)

        node_df = pd.DataFrame({
            "Node":                   list(G.nodes()),
            "In-Degree":              [in_deg[n]        for n in G.nodes()],
            "Out-Degree":             [out_deg[n]       for n in G.nodes()],
            "Local Clustering Coeff": [round(local_cc[n], 4) for n in G.nodes()],
            "Betweenness Centrality": [round(betw[n], 4)     for n in G.nodes()],
        }).sort_values("In-Degree", ascending=False).reset_index(drop=True)

        st.dataframe(node_df, use_container_width=True, height=320)

        # ── Degree distribution bar chart ─────
        st.markdown("<div class='section-title' style='margin-top:20px;'>Degree Distribution</div>",
                    unsafe_allow_html=True)

        fig_deg, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor="#0d0f14")
        for ax in axes:
            ax.set_facecolor("#141720")
            ax.tick_params(colors="#7a8194")
            for spine in ax.spines.values():
                spine.set_edgecolor("#242835")

        in_vals  = sorted(dict(G.in_degree()).values(), reverse=True)
        out_vals = sorted(dict(G.out_degree()).values(), reverse=True)

        axes[0].bar(range(len(in_vals)),  in_vals,  color="#00e5ff", alpha=0.85, width=0.7)
        axes[0].set_title("In-Degree Distribution",  color="#e8ecf0", fontfamily="monospace", fontsize=11)
        axes[0].set_xlabel("Node (ranked)", color="#7a8194", fontsize=9)
        axes[0].set_ylabel("Degree", color="#7a8194", fontsize=9)

        axes[1].bar(range(len(out_vals)), out_vals, color="#ff4081", alpha=0.85, width=0.7)
        axes[1].set_title("Out-Degree Distribution", color="#e8ecf0", fontfamily="monospace", fontsize=11)
        axes[1].set_xlabel("Node (ranked)", color="#7a8194", fontsize=9)

        plt.tight_layout()
        st.pyplot(fig_deg)
        plt.close(fig_deg)

        # ── Graph visualisation ───────────────
        st.markdown("<div class='section-title' style='margin-top:20px;'>Graph Visualisation</div>",
                    unsafe_allow_html=True)
        fig_g = draw_graph_basic(G, title="Directed YouTube Network")
        st.pyplot(fig_g)
        plt.close(fig_g)


# ─────────────────────────────────────────────
# ══════════  Q2 · COMMUNITY DETECTION  ══════
# ─────────────────────────────────────────────
elif page == "Q2 · Community Detection":

    st.markdown("""
    <div class='page-header'>Community <span>Detection</span></div>
    <div class='tag'>Q2 · Girvan-Newman Algorithm</div>
    <p style='color:#7a8194;font-size:14px;max-width:680px;line-height:1.7;margin-bottom:24px;'>
        Apply the <strong style='color:#e8ecf0;'>Girvan-Newman</strong> algorithm to
        iteratively remove high-betweenness edges and reveal the underlying community
        structure of the YouTube channel network.
    </p>
    """, unsafe_allow_html=True)

    if G is None:
        st.info("📂 Upload a CSV file or enable the sample dataset in the sidebar to begin.")
        st.stop()

    # ── Algorithm explainer ──────────────────
    with st.expander("▸  How does Girvan-Newman work?", expanded=False):
        st.markdown("""
        <div class='info-box'>
            The <strong>Girvan-Newman algorithm</strong> detects communities by progressively
            removing edges with the highest <em>edge betweenness centrality</em> — i.e., edges
            that sit on the most shortest paths between all pairs of nodes.<br/><br/>
            <strong>Steps:</strong><br/>
            1. Compute edge betweenness centrality for all edges.<br/>
            2. Remove the edge(s) with the highest betweenness.<br/>
            3. Repeat until the desired number of components (communities) is reached.<br/><br/>
            In a YouTube context, communities often correspond to <em>content niches</em>
            (e.g., tech channels, gaming channels, cooking channels) that share many
            cross-promotions internally but fewer links across niches.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color:#242835;margin:18px 0;'/>", unsafe_allow_html=True)

    # ── Controls ─────────────────────────────
    max_communities = min(G.number_of_nodes(), 8)
    col_ctrl1, col_ctrl2 = st.columns([2, 1])
    with col_ctrl1:
        k = st.slider(
            "Number of Communities",
            min_value=2,
            max_value=max_communities,
            value=min(3, max_communities),
            step=1,
            help="Select how many communities to split the network into.",
        )
    with col_ctrl2:
        st.markdown("<br/>", unsafe_allow_html=True)
        run_q2 = st.button("⟳  Detect Communities", key="run_q2")

    if run_q2 or True:   # auto-run

        with st.spinner("Running Girvan-Newman algorithm…"):
            try:
                communities = get_girvan_newman_communities(G, k)
            except Exception as e:
                st.error(f"Algorithm error: {e}")
                st.stop()

        actual_k = len(communities)

        # ── Summary metrics ───────────────────
        st.markdown("<hr style='border-color:#242835;margin:18px 0;'/>", unsafe_allow_html=True)
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Communities Found", actual_k)
        mc2.metric("Total Nodes",       G.number_of_nodes())
        mc3.metric("Avg Community Size", f"{G.number_of_nodes() / actual_k:.1f}")

        # ── Community membership table ────────
        st.markdown("<div class='section-title' style='margin-top:20px;'>Community Membership</div>",
                    unsafe_allow_html=True)

        comm_rows = []
        for i, comm in enumerate(communities):
            for node in sorted(comm):
                comm_rows.append({
                    "Community":  f"Community {i+1}",
                    "Node":       node,
                    "Size":       len(comm),
                    "Color":      PALETTE[i % len(PALETTE)],
                })
        comm_df = pd.DataFrame(comm_rows)

        # Colour-code community column using pandas Styler
        def colour_community(val):
            idx = int(val.split()[-1]) - 1
            hex_c = PALETTE[idx % len(PALETTE)]
            return f"color: {hex_c}; font-family: 'Space Mono', monospace; font-weight: 700;"

        styled = (comm_df[["Community", "Node", "Size"]]
                  .style.applymap(colour_community, subset=["Community"]))
        st.dataframe(styled, use_container_width=True, height=300)

        # ── Community size bar chart ──────────
        st.markdown("<div class='section-title' style='margin-top:20px;'>Community Sizes</div>",
                    unsafe_allow_html=True)

        fig_bar, ax_bar = plt.subplots(figsize=(8, 3.5), facecolor="#0d0f14")
        ax_bar.set_facecolor("#141720")
        for spine in ax_bar.spines.values():
            spine.set_edgecolor("#242835")
        ax_bar.tick_params(colors="#7a8194")

        labels = [f"C{i+1}" for i in range(actual_k)]
        sizes  = [len(c) for c in communities]
        colors_bar = [PALETTE[i % len(PALETTE)] for i in range(actual_k)]

        bars = ax_bar.bar(labels, sizes, color=colors_bar, alpha=0.88, width=0.6)
        for bar, sz in zip(bars, sizes):
            ax_bar.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.1, str(sz),
                        ha="center", va="bottom",
                        color="#e8ecf0", fontsize=10, fontfamily="monospace")

        ax_bar.set_ylabel("Node Count", color="#7a8194", fontsize=9)
        ax_bar.set_title("Nodes per Community", color="#e8ecf0",
                         fontfamily="monospace", fontsize=11)
        plt.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

        # ── Community graph visualisation ─────
        st.markdown("<div class='section-title' style='margin-top:20px;'>Community Graph</div>",
                    unsafe_allow_html=True)
        fig_comm = draw_community_graph(
            G, communities,
            title=f"Girvan-Newman Communities (k = {actual_k})"
        )
        st.pyplot(fig_comm)
        plt.close(fig_comm)

        # ── Result interpretation ─────────────
        st.markdown(f"""
        <div class='info-box' style='margin-top:18px;'>
            <strong>📊 Interpretation</strong><br/>
            The network was partitioned into <strong>{actual_k} communities</strong> using the
            Girvan-Newman algorithm.  The largest community has
            <strong>{max(len(c) for c in communities)} nodes</strong> and the smallest has
            <strong>{min(len(c) for c in communities)} node(s)</strong>.<br/><br/>
            Communities with many nodes and dense internal links suggest tightly-coupled
            content niches (e.g., a group of tech channels that frequently reference each
            other). Smaller communities may represent niche sub-topics or bridge channels
            that connect otherwise separate parts of the network.
        </div>
        """, unsafe_allow_html=True)
