import numpy as np
import networkx as nx
import csv
import matplotlib.pyplot as plt
import statistics

print("Just got here")
adj_mat = np.loadtxt('network_21.csv', delimiter=',')

adj_mat[adj_mat <1] = 0
adj_mat[adj_mat >1] = 1

#Uncomment this if you want to look at just excititory neurons
#adj_mat = adj_mat[0:4000, 0:4000]
#Uncomment this if you want to look at just inhibitory neurons
#adj_mat = adj_mat[4000:5000, 4000:5000]

network = nx.from_numpy_array(adj_mat, create_using=nx.DiGraph)


print("I'm on it boss!")

bc = nx.betweenness_centrality(network, normalized=True)


values_list = list(bc.values())

values_list.sort(reverse=True)

sample_sd = statistics.stdev(values_list)
avg = statistics.mean(values_list)
print("average: ",avg)
print("standev: ",sample_sd)

# Create the plot. make sure to adjust the range of x values appropriately
plt.plot(range(5000),values_list)

# Add labels and title
plt.xlabel("Node")
plt.ylabel("Centrality")
plt.title("Node centralities on a trained graph")

plt.savefig("untrained_centralities.png", dpi=300, bbox_inches="tight")
#plt.show()

#avg_length = nx.average_shortest_path_length(innetwork)
#print("inhibitory avg_length:", avg_length)

#clustering = nx.average_clustering(innetwork)
#print("inhibitory clustering:",clustering)

#avg_length = nx.average_shortest_path_length(exnetwork)
#print("exititory avg_length:", avg_length)

#clustering = nx.average_clustering(exnetwork)
#print("exititory clustering:",clustering)