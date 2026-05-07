"""
YouTube Network Analysis Dashboard — Main Application
=======================================================
A Streamlit-based interactive dashboard for network analysis.
Covers Q1 (Graph Metrics) and Q2 (Community Detection via Girvan-Newman).
"""

import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import pandas as pd
import os

from helpers import (
    build_graph, sample_edge_list, draw_graph_basic,
    draw_community_graph, get_girvan_newman_communities,
    PALETTE, BG_COLOR, SURFACE_COLOR, BORDER_COLOR, TEXT_COLOR, MUTED_COLOR,
)
from components import (
    sidebar_brand, sidebar_dataset_label, sidebar_footer,
    neon_divider, page_header, section_title, info_box,
)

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
# LOAD CSS
# ─────────────────────────────────────────────
css_path = os.path.join(os.path.dirname(__file__), "styles.css")
with open(css_path) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# PLOTLY HELPERS (interactive charts)
# ─────────────────────────────────────────────
def plotly_degree_distribution(G):
    """Interactive dual degree distribution chart."""
    nodes = list(G.nodes())
    in_deg = dict(G.in_degree())
    out_deg = dict(G.out_degree())
    sorted_in = sorted(nodes, key=lambda n: in_deg[n], reverse=True)
    sorted_out = sorted(nodes, key=lambda n: out_deg[n], reverse=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[n[:12] for n in sorted_in], y=[in_deg[n] for n in sorted_in],
        name="In-Degree",
        marker=dict(
            color=[in_deg[n] for n in sorted_in],
            colorscale=[[0, "#cfd5e6"], [0.5, "#00e5ff"], [1, "#d500f9"]],
            line=dict(width=1, color="#00e5ff"),
        ),
        hovertemplate="<b>%{x}</b><br>In-Degree: %{y}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=[n[:12] for n in sorted_out], y=[out_deg[n] for n in sorted_out],
        name="Out-Degree",
        marker=dict(
            color=[out_deg[n] for n in sorted_out],
            colorscale=[[0, "#0a0c12"], [0.5, "#ff4081"], [1, "#ffea00"]],
            line=dict(width=1, color="#ff4081"),
        ),
        visible=False,
        hovertemplate="<b>%{x}</b><br>Out-Degree: %{y}<extra></extra>",
    ))

    fig.update_layout(
        updatemenus=[dict(
            type="buttons", direction="right",
            x=0.5, xanchor="center", y=1.15,
            buttons=[
                dict(label="▸ In-Degree", method="update",
                     args=[{"visible": [True, False]}, {"title.text": "In-Degree Distribution"}]),
                dict(label="▸ Out-Degree", method="update",
                     args=[{"visible": [False, True]}, {"title.text": "Out-Degree Distribution"}]),
                dict(label="▸ Both", method="update",
                     args=[{"visible": [True, True]}, {"title.text": "Degree Distribution (Both)"}]),
            ],
            font=dict(family="Space Mono", size=11, color="#00e5ff"),
            bgcolor="#111422", bordercolor="#1e2235",
        )],
        title=dict(text="In-Degree Distribution", font=dict(family="Space Mono", size=14, color=TEXT_COLOR)),
        paper_bgcolor=BG_COLOR, plot_bgcolor=SURFACE_COLOR,
        font=dict(family="DM Sans", color=MUTED_COLOR),
        xaxis=dict(gridcolor=BORDER_COLOR, title="Channel", tickangle=-40),
        yaxis=dict(gridcolor=BORDER_COLOR, title="Degree"),
        barmode="group", height=420,
        hoverlabel=dict(bgcolor="#141830", font_size=12, font_family="Space Mono"),
        margin=dict(t=80, b=60),
    )
    return fig


def plotly_community_sizes(communities):
    """Interactive community size chart with pie + bar toggle."""
    labels = [f"Community {i+1}" for i in range(len(communities))]
    sizes = [len(c) for c in communities]
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(communities))]
    members = [", ".join(sorted(c)[:5]) + ("..." if len(c) > 5 else "") for c in communities]

    fig = go.Figure()
    # Bar chart trace
    fig.add_trace(go.Bar(
        x=labels, y=sizes,
        marker=dict(color=colors, line=dict(width=2, color="#0a0c12"),
                    opacity=0.9),
        text=sizes, textposition="outside",
        textfont=dict(family="Space Mono", size=13, color=TEXT_COLOR),
        hovertemplate="<b>%{x}</b><br>Nodes: %{y}<br>Members: %{customdata}<extra></extra>",
        customdata=members,
    ))
    # Pie chart trace (hidden)
    fig.add_trace(go.Pie(
        labels=labels, values=sizes,
        marker=dict(colors=colors, line=dict(color="#0a0c12", width=2)),
        textinfo="label+percent", textfont=dict(family="Space Mono", size=11),
        hovertemplate="<b>%{label}</b><br>Nodes: %{value}<br>Share: %{percent}<extra></extra>",
        hole=0.45, visible=False,
    ))

    fig.update_layout(
        updatemenus=[dict(
            type="buttons", direction="right",
            x=0.5, xanchor="center", y=1.15,
            buttons=[
                dict(label="▸ Bar Chart", method="update",
                     args=[{"visible": [True, False]}, {"title.text": "Community Sizes — Bar"}]),
                dict(label="▸ Donut Chart", method="update",
                     args=[{"visible": [False, True]}, {"title.text": "Community Sizes — Donut"}]),
            ],
            font=dict(family="Space Mono", size=11, color="#00e5ff"),
            bgcolor="#111422", bordercolor="#1e2235",
        )],
        title=dict(text="Community Sizes — Bar",
                   font=dict(family="Space Mono", size=14, color=TEXT_COLOR)),
        paper_bgcolor=BG_COLOR, plot_bgcolor=SURFACE_COLOR,
        font=dict(family="DM Sans", color=MUTED_COLOR),
        xaxis=dict(gridcolor=BORDER_COLOR),
        yaxis=dict(gridcolor=BORDER_COLOR, title="Node Count"),
        height=420,
        hoverlabel=dict(bgcolor="#141830", font_size=12, font_family="Space Mono"),
        margin=dict(t=80),
    )
    return fig


def plotly_centrality_radar(node_df):
    """Radar chart showing top-5 nodes by betweenness centrality."""
    top5 = node_df.nlargest(5, "Betweenness Centrality")
    cats = top5["Node"].tolist()
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=top5["Betweenness Centrality"].tolist(),
        theta=cats, fill="toself", name="Betweenness",
        fillcolor="rgba(0,229,255,0.15)",
        line=dict(color="#00e5ff", width=2),
        marker=dict(size=8, color="#00e5ff"),
    ))
    fig.add_trace(go.Scatterpolar(
        r=top5["Local Clustering Coeff"].tolist(),
        theta=cats, fill="toself", name="Clustering",
        fillcolor="rgba(255,64,129,0.15)",
        line=dict(color="#ff4081", width=2),
        marker=dict(size=8, color="#ff4081"),
    ))
    fig.update_layout(
        polar=dict(
            bgcolor=SURFACE_COLOR,
            angularaxis=dict(gridcolor=BORDER_COLOR, linecolor=BORDER_COLOR, tickfont=dict(color=MUTED_COLOR, size=10)),
            radialaxis=dict(gridcolor=BORDER_COLOR, linecolor=BORDER_COLOR, tickfont=dict(color=MUTED_COLOR, size=9)),
        ),
        title=dict(text="Top-5 Nodes — Centrality vs Clustering",
                   font=dict(family="Space Mono", size=14, color=TEXT_COLOR)),
        paper_bgcolor=BG_COLOR,
        font=dict(family="DM Sans", color=MUTED_COLOR),
        legend=dict(font=dict(color=TEXT_COLOR, size=11)),
        height=400, margin=dict(t=70),
        hoverlabel=dict(bgcolor="#141830", font_size=12, font_family="Space Mono"),
    )
    return fig


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown(sidebar_brand(), unsafe_allow_html=True)

    page = st.radio(
        "Select Module",
        ["Q1 · Graph Metrics", "Q2 · Community Detection"],
        label_visibility="collapsed",
    )

    st.markdown(neon_divider(), unsafe_allow_html=True)
    st.markdown(sidebar_dataset_label(), unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload CSV (source, target)", type=["csv"],
        help="CSV must have columns named 'source' and 'target'.",
    )
    use_sample = st.checkbox("Use built-in sample dataset", value=True)

    st.markdown(neon_divider(), unsafe_allow_html=True)
    st.markdown(sidebar_footer(), unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DATA LOADING & GRAPH BUILDING (Cached)
# ─────────────────────────────────────────────
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df.columns = [c.lower().strip() for c in df.columns]
    return df

@st.cache_data
def get_graph(df, sample_size=None):
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
    return build_graph(df)

df_edges = None
if uploaded_file is not None:
    try:
        df_edges = load_data(uploaded_file)
        if "source" not in df_edges.columns or "target" not in df_edges.columns:
            st.sidebar.error("CSV must contain 'source' and 'target' columns.")
            df_edges = None
    except Exception as e:
        st.sidebar.error(f"Error reading file: {e}")
elif use_sample:
    df_edges = sample_edge_list()

G = None
if df_edges is not None:
    # Safety check for massive datasets
    if len(df_edges) > 10000:
        st.sidebar.warning(f"Large dataset detected ({len(df_edges):,} edges).")
        sample_val = st.sidebar.slider("Sample size for analysis", 1000, 10000, 5000, 
                                      help="Large files must be sampled for real-time analysis.")
        
        # Explicit button for large files to give user control
        if st.sidebar.button("🚀 Load & Analyze Sample"):
            G = get_graph(df_edges, sample_size=sample_val)
            st.success(f"Sampled {sample_val} edges for analysis.")
    else:
        G = get_graph(df_edges)

    if G is None and len(df_edges) > 0:
        st.info("Click 'Load & Analyze Sample' in the sidebar to view results for this large file.")


# ═══════════════════════════════════════════════
#   Q1 · GRAPH METRICS
# ═══════════════════════════════════════════════
if page == "Q1 · Graph Metrics":

    st.markdown(page_header(
        "Graph", "Metrics", "Q1 · Structural Analysis",
        "Load an edge-list dataset, construct a directed graph, and compute key structural "
        "metrics including <strong style='color:#e8ecf0;'>Clustering Coefficient</strong> "
        "and <strong style='color:#e8ecf0;'>Graph Density</strong>."
    ), unsafe_allow_html=True)

    if G is None:
        st.info("📂 Upload a CSV file or enable the sample dataset in the sidebar to begin.")
        st.stop()

    # ── Dataset preview ──
    with st.expander("▸  Dataset Preview", expanded=False):
        st.dataframe(df_edges, use_container_width=True, height=200)
        st.caption(f"{len(df_edges)} edges loaded · "
                   f"{df_edges['source'].nunique()} unique sources · "
                   f"{df_edges['target'].nunique()} unique targets")

    st.markdown(neon_divider(), unsafe_allow_html=True)

    # ── Metrics ──
    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()
    density = nx.density(G)
    avg_clustering = nx.average_clustering(G)
    is_weakly_conn = nx.is_weakly_connected(G)
    num_scc = nx.number_strongly_connected_components(G)
    num_wcc = nx.number_weakly_connected_components(G)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nodes", num_nodes)
    c2.metric("Edges", num_edges)
    c3.metric("Graph Density", f"{density:.4f}")
    c4.metric("Avg Clustering Coeff", f"{avg_clustering:.4f}")

    c5, c6, c7 = st.columns(3)
    c5.metric("Weakly Connected?", "Yes" if is_weakly_conn else "No")
    c6.metric("Strongly Connected Components", num_scc)
    c7.metric("Weakly Connected Components", num_wcc)

    # ── Explanations ──
    st.markdown(info_box(
        "<strong>📐 Graph Density</strong> measures how many edges exist compared to the "
        "maximum possible. A value of <em>0</em> means no connections; <em>1</em> means fully "
        "connected. In YouTube networks, low density is typical."
    ), unsafe_allow_html=True)
    st.markdown(info_box(
        "<strong>🔗 Clustering Coefficient</strong> quantifies how likely neighbours of a node "
        "are also connected — measuring <em>triadic closure</em>. High values suggest tight-knit "
        "clusters of cross-promoting channels."
    ), unsafe_allow_html=True)

    st.markdown(neon_divider(), unsafe_allow_html=True)

    # ── Per-node metrics table ──
    st.markdown(section_title("Per-Node Metrics"), unsafe_allow_html=True)

    in_deg = dict(G.in_degree())
    out_deg = dict(G.out_degree())
    
    # Safety check for heavy metrics
    if num_nodes > 2000:
        st.warning("⚠️ Graph is large. Complex metrics (Betweenness, Clustering) are disabled to prevent freezing.")
        local_cc = {n: 0 for n in G.nodes()}
        betw = {n: 0 for n in G.nodes()}
    else:
        with st.spinner("Computing complex metrics..."):
            local_cc = nx.clustering(G.to_undirected())
            betw = nx.betweenness_centrality(G)

    node_df = pd.DataFrame({
        "Node": list(G.nodes()),
        "In-Degree": [in_deg[n] for n in G.nodes()],
        "Out-Degree": [out_deg[n] for n in G.nodes()],
        "Local Clustering Coeff": [round(local_cc[n], 4) for n in G.nodes()],
        "Betweenness Centrality": [round(betw[n], 4) for n in G.nodes()],
    }).sort_values("In-Degree", ascending=False).reset_index(drop=True)

    st.dataframe(node_df, use_container_width=True, height=320)

    # ── Interactive degree distribution ──
    st.markdown(section_title("Degree Distribution (Interactive)"), unsafe_allow_html=True)
    st.plotly_chart(plotly_degree_distribution(G), use_container_width=True)

    # ── Radar chart ──
    st.markdown(section_title("Centrality Radar"), unsafe_allow_html=True)
    st.plotly_chart(plotly_centrality_radar(node_df), use_container_width=True)

    # ── Graph visualisation ──
    st.markdown(section_title("Graph Visualisation"), unsafe_allow_html=True)
    fig_g = draw_graph_basic(G, title="Directed YouTube Network")
    st.pyplot(fig_g)
    plt.close(fig_g)


# ═══════════════════════════════════════════════
#   Q2 · COMMUNITY DETECTION
# ═══════════════════════════════════════════════
elif page == "Q2 · Community Detection":

    st.markdown(page_header(
        "Community", "Detection", "Q2 · Girvan-Newman Algorithm",
        "Apply the <strong style='color:#e8ecf0;'>Girvan-Newman</strong> algorithm to "
        "iteratively remove high-betweenness edges and reveal the underlying community "
        "structure of the YouTube channel network."
    ), unsafe_allow_html=True)

    if G is None:
        st.info("📂 Upload a CSV file or enable the sample dataset in the sidebar to begin.")
        st.stop()

    # ── Algorithm explainer ──
    with st.expander("▸  How does Girvan-Newman work?", expanded=False):
        st.markdown(info_box(
            "The <strong>Girvan-Newman algorithm</strong> detects communities by progressively "
            "removing edges with the highes6789t <em>edge betweenness centrality</em>.<br/><br/>"
            "<strong>Steps:</strong><br/>"
            "1. Compute edge betweenness centrality for all edges.<br/>"
            "2. Remove the edge(s) with the highest betweenness.<br/>"
            "3. Repeat until the desired number of communities is reached.<br/><br/>"
            "In a YouTube context, communities often correspond to <em>content niches</em> "
            "that share many cross-promotions internally but fewer links across niches."
        ), unsafe_allow_html=True)

    st.markdown(neon_divider(), unsafe_allow_html=True)

    # ── Controls ──
    max_communities = min(G.number_of_nodes(), 8)
    col_ctrl1, col_ctrl2 = st.columns([2, 1])
    with col_ctrl1:
        k = st.slider("Number of Communities", min_value=2,
                       max_value=max_communities,
                       value=min(3, max_communities), step=1,
                       help="Select how many communities to split the network into.")
    with col_ctrl2:
        st.markdown("<br/>", unsafe_allow_html=True)
        run_q2 = st.button("⟳  Detect Communities", key="run_q2")

    if run_q2 or True:  # auto-run
        # Safety check for Girvan-Newman
        if G.number_of_nodes() > 500:
            st.error("❌ Girvan-Newman is too slow for graphs > 500 nodes. Please sample the dataset in the sidebar first.")
            st.stop()
            
        with st.spinner("Running Girvan-Newman algorithm…"):
            try:
                communities = get_girvan_newman_communities(G, k)
            except Exception as e:
                st.error(f"Algorithm error: {e}")
                st.stop()

        actual_k = len(communities)

        # ── Summary metrics ──
        st.markdown(neon_divider(), unsafe_allow_html=True)
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Communities Found", actual_k)
        mc2.metric("Total Nodes", G.number_of_nodes())
        mc3.metric("Avg Community Size", f"{G.number_of_nodes() / actual_k:.1f}")

        # ── Community membership table ──
        st.markdown(section_title("Community Membership"), unsafe_allow_html=True)

        comm_rows = []
        for i, comm in enumerate(communities):
            for node in sorted(comm):
                comm_rows.append({
                    "Community": f"Community {i+1}",
                    "Node": node,
                    "Size": len(comm),
                    "Color": PALETTE[i % len(PALETTE)],
                })
        comm_df = pd.DataFrame(comm_rows)

        def colour_community(val):
            idx = int(val.split()[-1]) - 1
            hex_c = PALETTE[idx % len(PALETTE)]
            return f"color: {hex_c}; font-family: 'Space Mono', monospace; font-weight: 700;"

        styled = (comm_df[["Community", "Node", "Size"]]
                  .style.applymap(colour_community, subset=["Community"]))
        st.dataframe(styled, use_container_width=True, height=300)

        # ── Interactive community sizes ──
        st.markdown(section_title("Community Sizes (Interactive)"), unsafe_allow_html=True)
        st.plotly_chart(plotly_community_sizes(communities), use_container_width=True)

        # ── Community graph visualisation ──
        st.markdown(section_title("Community Graph"), unsafe_allow_html=True)
        fig_comm = draw_community_graph(
            G, communities, title=f"Girvan-Newman Communities (k = {actual_k})")
        st.pyplot(fig_comm)
        plt.close(fig_comm)

        # ── Result interpretation ──
        st.markdown(info_box(
            f"<strong>📊 Interpretation</strong><br/>"
            f"The network was partitioned into <strong>{actual_k} communities</strong> using the "
            f"Girvan-Newman algorithm. The largest community has "
            f"<strong>{max(len(c) for c in communities)} nodes</strong> and the smallest has "
            f"<strong>{min(len(c) for c in communities)} node(s)</strong>.<br/><br/>"
            f"Communities with many nodes and dense internal links suggest tightly-coupled "
            f"content niches. Smaller communities may represent niche sub-topics or bridge "
            f"channels connecting separate parts of the network."
        ), unsafe_allow_html=True)
