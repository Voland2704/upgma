import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.spatial.distance import cosine
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram

def upgma(similarity_matrix, labels):

    distance_matrix = 1 - similarity_matrix

    clusters = [[label] for label in labels]
    tree = []

    while len(clusters) > 1:
        min_dist = float('inf')
        closest_pair = (None, None)

        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                if distance_matrix[i, j] < min_dist:
                    min_dist = distance_matrix[i, j]
                    closest_pair = (i, j)

        i, j = closest_pair
        new_cluster = clusters[i] + clusters[j]
        tree.append((clusters[i], clusters[j], min_dist))

        new_distances = []
        for k in range(len(clusters)):
            if k != i and k != j:
                mean_dist = (distance_matrix[i, k] + distance_matrix[j, k]) / 2
                new_distances.append(mean_dist)

        clusters.pop(j)
        clusters.pop(i)
        clusters.append(new_cluster)

        distance_matrix = np.delete(distance_matrix, (i, j), axis=0)
        distance_matrix = np.delete(distance_matrix, (i, j), axis=1)

        new_distances = np.array(new_distances)
        distance_matrix = np.vstack([distance_matrix, new_distances])
        new_distances = np.append(new_distances, 0)
        distance_matrix = np.column_stack([distance_matrix, new_distances])

    return tree, clusters

def plot_dendrogram(tree, labels):

    linkage_matrix = []
    label_map = {label: i for i, label in enumerate(labels)}
    cluster_count = len(labels)

    for cluster1, cluster2, dist in tree:
        idx1 = label_map.get(tuple(cluster1)[0], cluster_count)
        if idx1 == cluster_count:
            label_map[tuple(cluster1)[0]] = cluster_count
            cluster_count += 1

        idx2 = label_map.get(tuple(cluster2)[0], cluster_count)
        if idx2 == cluster_count:
            label_map[tuple(cluster2)[0]] = cluster_count
            cluster_count += 1

        new_cluster = tuple(sorted(cluster1 + cluster2))

        linkage_matrix.append([idx1, idx2, dist, len(new_cluster)])

        label_map[new_cluster[0]] = cluster_count
        cluster_count += 1

    linkage_matrix = np.array(linkage_matrix)

    dendrogram(linkage_matrix, labels=labels)
    plt.xlabel("Samples")
    plt.ylabel("Distance")
    plt.title("UPGMA Dendrogram")
    plt.show()


filename = input("Enter the filename of the Excel file (e.g., 'preference_matrix.xlsx'): ")


if not os.path.isfile(filename):
    print(f"Error: File '{filename}' not found in the current directory.")
else:

    preference_matrix = pd.read_excel(filename, index_col=0)


    labels = preference_matrix.index.tolist()

    similarity_matrix = 1 - squareform(pdist(preference_matrix, metric='cosine'))

    tree, final_clusters = upgma(similarity_matrix, labels)

    plot_dendrogram(tree, labels)
