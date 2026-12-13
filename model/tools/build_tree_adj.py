import argparse
import csv
import os
import pandas as pd
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import squareform


def load_edge_list(distance_csv):
    edges = []
    node_ids = set()
    with open(distance_csv, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            src = int(row["from"])
            dst = int(row["to"])
            cost = float(row["cost"])
            edges.append((src, dst, cost))
            node_ids.add(src)
            node_ids.add(dst)
    return edges, sorted(node_ids)


def build_distance_matrix(edges, nodes):
    index = {node_id: idx for idx, node_id in enumerate(nodes)}
    n = len(nodes)
    dist = np.full((n, n), np.inf, dtype=np.float64)
    np.fill_diagonal(dist, 0.0)
    for src, dst, cost in edges:
        i, j = index[src], index[dst]
        dist[i, j] = min(dist[i, j], cost)
        dist[j, i] = min(dist[j, i], cost)
    graph = csr_matrix(dist)
    return shortest_path(graph, directed=False)



def build_tree_adj(dist_matrix, method="average"):
    condensed = squareform(dist_matrix, checks=False)
    linkage_mat = linkage(condensed, method=method)
    n = dist_matrix.shape[0]
    clusters = {i: [i] for i in range(n)}
    tree_adj = np.zeros((n, n), dtype=np.float32)

    for step, (left, right, _, _) in enumerate(linkage_mat, start=1):
        left = int(left)
        right = int(right)
        left_nodes = clusters[left]
        right_nodes = clusters[right]
        sub = dist_matrix[np.ix_(left_nodes, right_nodes)]
        min_idx = np.unravel_index(np.argmin(sub), sub.shape)
        u = left_nodes[min_idx[0]]
        v = right_nodes[min_idx[1]]
        tree_adj[u, v] = 1.0
        tree_adj[v, u] = 1.0
        clusters[n + step - 1] = left_nodes + right_nodes
    return tree_adj


def save_adj(adj, output_path):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    if output_path.endswith(".npz"):
        np.savez_compressed(output_path, adj=adj)
    else:
        np.save(output_path, adj)

def build_dist_matrix_from_csv(csv_path: str, num_nodes: int) -> np.ndarray:
    df = pd.read_csv(csv_path)  # columns: from,to,cost

    dist = np.full((num_nodes, num_nodes), np.inf, dtype=np.float64)
    np.fill_diagonal(dist, 0.0)

    for f, t, c in zip(df["from"].values, df["to"].values, df["cost"].values):
        i = int(f); j = int(t)
        w = float(c)
        if 0 <= i < num_nodes and 0 <= j < num_nodes:
            # 你的 csv 可能同一对点多条边：取更小的 cost 更合理
            if w < dist[i, j]:
                dist[i, j] = w
            if w < dist[j, i]:
                dist[j, i] = w  # 当作无向图（更符合“距离”）

    return dist

def parse_args():
    parser = argparse.ArgumentParser(description="Build tree adjacency from distance CSV.")
    parser.add_argument("--distance-csv", required=True, help="Path to distance.csv")
    parser.add_argument("--output", required=True, help="Output .npy path")
    parser.add_argument("--method", default="average", help="Linkage method: average/ward/complete")
    parser.add_argument("--num-nodes", type=int, required=True)
    return parser.parse_args()
def main():
    args = parse_args()
   
   # 1) 稀疏距离矩阵（N×N）
    dist_matrix = build_dist_matrix_from_csv(args.distance_csv, args.num_nodes)

    # 2) 最短路补全
    graph = csr_matrix(dist_matrix)
    dist_full = shortest_path(csgraph=graph, directed=False, unweighted=False)

    # 3) inf / nan 兜底成大值（保证 linkage 可用）
    finite = dist_full[np.isfinite(dist_full)]
    if finite.size == 0:
        raise ValueError("No finite distances found after shortest_path; check distance.csv")
    max_finite = finite.max()
    fill_value = max_finite * 10.0 + 1.0
    dist_full[~np.isfinite(dist_full)] = fill_value
    np.fill_diagonal(dist_full, 0.0)

    # 4) 层次聚类生成树先验邻接
    tree_adj = build_tree_adj(dist_full, method=args.method)

    # 5) 保存为纯 float32，禁止 pickle
    np.save(args.output, tree_adj.astype(np.float32), allow_pickle=False)
    print("saved:", args.output, "shape:", tree_adj.shape, "dtype:", tree_adj.dtype)

    

if __name__ == "__main__":
    main()