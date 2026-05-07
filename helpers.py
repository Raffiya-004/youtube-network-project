"""
helpers.py — Graph construction, drawing, and analysis utilities.
"""

import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from itertools import islice
from networkx.algorithms.community.centrality import girvan_newman

# ── Color palette ──
PALETTE = [
    "#00e5ff", "#ff4081", "#00e676", "#ffea00", "#ff6d00",
    "#d500f9", "#76ff03", "#ff1744", "#00b0ff", "#f50057",
    "#69f0ae", "#ffd740", "#40c4ff", "#ea80fc", "#b2ff59",
]

BG_COLOR = "#0a0c12"
SURFACE_COLOR = "#111422"
BORDER_COLOR = "#1e2235"
TEXT_COLOR = "#e8ecf0"
MUTED_COLOR = "#7a8194"


def build_graph(df: pd.DataFrame) -> nx.DiGraph:
    """Construct a directed graph from an edge-list DataFrame."""
    G = nx.DiGraph()
    for _, row in df.iterrows():
        G.add_edge(str(row["source"]).strip(), str(row["target"]).strip())
    return G


def sample_edge_list() -> pd.DataFrame:
    """Return a built-in sample 15-node YouTube-style edge list."""
    edges = [
        ("TechReviews", "GadgetWorld"), ("TechReviews", "AIExplained"),
        ("GadgetWorld", "TechReviews"), ("GadgetWorld", "UnboxKing"),
        ("AIExplained", "TechReviews"), ("AIExplained", "DataSciHub"),
        ("DataSciHub", "AIExplained"), ("DataSciHub", "PythonPro"),
        ("PythonPro", "DataSciHub"), ("PythonPro", "CodeCraft"),
        ("CodeCraft", "PythonPro"), ("CodeCraft", "DevTips"),
        ("DevTips", "CodeCraft"), ("DevTips", "WebWizard"),
        ("WebWizard", "DevTips"), ("WebWizard", "DesignLab"),
        ("DesignLab", "WebWizard"), ("DesignLab", "PixelPerfect"),
        ("PixelPerfect", "DesignLab"), ("PixelPerfect", "CreativeHub"),
        ("CreativeHub", "PixelPerfect"), ("CreativeHub", "FilmFreaks"),
        ("FilmFreaks", "CreativeHub"), ("FilmFreaks", "CinemaScope"),
        ("CinemaScope", "FilmFreaks"), ("CinemaScope", "TechReviews"),
        ("UnboxKing", "GadgetWorld"), ("UnboxKing", "TechReviews"),
        ("AIExplained", "PythonPro"), ("DesignLab", "CreativeHub"),
    ]
    return pd.DataFrame(edges, columns=["source", "target"])


def draw_graph_basic(G: nx.DiGraph, title: str = "Network Graph"):
    """Draw basic directed graph with enhanced neon dark theme."""
    fig, ax = plt.subplots(figsize=(10, 7), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    pos = nx.spring_layout(G, seed=42, k=1.5 / max(1, np.sqrt(G.number_of_nodes())))
    degrees = dict(G.degree())
    node_sizes = [350 + degrees[n] * 140 for n in G.nodes()]

    # Draw edges with gradient-like coloring
    nx.draw_networkx_edges(G, pos, ax=ax, arrows=True,
                           arrowstyle="-|>", arrowsize=16,
                           edge_color="#d7dae6", width=1.5,
                           connectionstyle="arc3,rad=0.1",
                           alpha=0.7)

    # Draw glowing halo behind nodes
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=[s * 1.6 for s in node_sizes],
                           node_color="#00e5ff", alpha=0.08, linewidths=0)

    # Draw main nodes with gradient-mapped colors
    color_vals = [degrees[n] for n in G.nodes()]
    nodes = nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes,
                                   node_color=color_vals, cmap=plt.cm.cool,
                                   alpha=0.92, linewidths=1.5,
                                   edgecolors="#00e5ff")
    nodes.set_zorder(3)

    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8,
                            font_color=BG_COLOR, font_weight="bold")

    ax.set_title(title, fontfamily="monospace", fontsize=14,
                 color=TEXT_COLOR, pad=16)
    ax.axis("off")
    plt.tight_layout()
    return fig


def draw_community_graph(G: nx.DiGraph, communities: list, title: str):
    """Draw graph with community-coloured nodes and glow effects."""
    fig, ax = plt.subplots(figsize=(10, 7), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    pos = nx.spring_layout(G, seed=42, k=1.5 / max(1, np.sqrt(G.number_of_nodes())))

    node_color_map = {}
    for idx, comm in enumerate(communities):
        for node in comm:
            node_color_map[node] = PALETTE[idx % len(PALETTE)]

    colors = [node_color_map.get(n, "#aaaaaa") for n in G.nodes()]
    degrees = dict(G.degree())
    node_sizes = [350 + degrees[n] * 140 for n in G.nodes()]

    nx.draw_networkx_edges(G, pos, ax=ax, arrows=True,
                           arrowstyle="-|>", arrowsize=16,
                           edge_color="#dfe2ec", width=1.5,
                           connectionstyle="arc3,rad=0.1", alpha=0.7)

    # Glow halo per community color
    for n in G.nodes():
        x, y = pos[n]
        ax.scatter(x, y, s=node_sizes[list(G.nodes()).index(n)] * 2,
                   c=node_color_map.get(n, "#aaa"), alpha=0.08, zorder=1)

    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes,
                           node_color=colors, alpha=0.92, linewidths=1.5,
                           edgecolors="#dde0e7")
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8,
                            font_color=BG_COLOR, font_weight="bold")

    patches = [mpatches.Patch(color=PALETTE[i % len(PALETTE)],
                              label=f"Community {i+1} ({len(c)} nodes)")
               for i, c in enumerate(communities)]
    legend = ax.legend(handles=patches, loc="upper left", framealpha=0.2,
                       labelcolor="white", facecolor=SURFACE_COLOR,
                       edgecolor=BORDER_COLOR, fontsize=9)
    legend.get_frame().set_linewidth(0.5)

    ax.set_title(title, fontfamily="monospace", fontsize=14,
                 color=TEXT_COLOR, pad=16)
    ax.axis("off")
    plt.tight_layout()
    return fig


def get_girvan_newman_communities(G: nx.Graph, k: int):
    """Return the partition at level k using Girvan-Newman."""
    undirected = G.to_undirected()
    comp = girvan_newman(undirected)
    limited = islice(comp, k - 1)
    result = None
    for result in limited:
        pass
    if result is None:
        return [set(undirected.nodes())]
    return [set(c) for c in result]
