import torch
from torch.utils.data import Dataset
from typing import List


class GraphDataset(Dataset):
    def __init__(self, n_graphs: int, n_depots: int, n_nodes: List[int], batch_size: int = None,
                 use_deterministic_generator: bool = False, scale=1.0, device='cpu'):
        """
        Class for generating and storage graphs data. Random mode is used if batch_size is not None
        :param n_graphs: number of graphs with the same n_nodes. n_graphs % batch_size == 0 must holds
        :param n_depots: number of depots
        :param n_nodes: number of nodes in graphs. May be int or Tuple[int]
        :param batch_size: number of graphs in each batch
        :param use_deterministic_generator: if this flag and use_random set to True, generate and storage deterministic data
        :param scale: all coords belongs to [0; scale]^2
        :param device: device
        """
        self.use_random = batch_size is not None
        if self.use_random:
            self.batch_size = batch_size
            assert len(n_nodes) == 1, "In random mode, n_nodes must have exactly 1 element"
            assert n_graphs % batch_size == 0, "n_graphs must be divisible by batch_size"
        self.n_graphs = n_graphs
        self.n_nodes = n_nodes
        self.n_depots = n_depots
        self.scale = scale
        self.device = device

        if not self.use_random:
            if use_deterministic_generator:
                gen = torch.Generator().manual_seed(42)
            else:
                gen = None

            self.all_depots = []
            self.all_coords = []
            for n in n_nodes:
                coords, depots = self.generate_data_(n_graphs, n, n_depots, device, scale, gen)
                self.all_depots.append(depots)
                self.all_coords.append(coords)

    def __len__(self):
        if self.use_random:
            return self.n_graphs // self.batch_size
        return self.n_graphs * len(self.n_nodes)

    def generate_data_(self, n_graphs, n_nodes, n_depots, device, scale=1.0, gen=None):
        coords = torch.rand((n_graphs, n_nodes, 2), generator=gen, device=device) * scale
        weights = torch.ones(n_nodes, device=device).expand(n_graphs, -1)
        depots = torch.multinomial(weights, num_samples=n_depots, replacement=False, generator=gen)
        return coords, depots

    # def __iter__(self):
    #     assert self.use_random, "In determined mode, use __getitem__ instead of __iter__"
    #     for _ in range(self.n_graphs // self.batch_size):
    #         coords, depots = self.generate_data_(self.batch_size, self.n_nodes[0], self.n_depots, self.device, self.scale)
    #         yield coords, depots

    def __getitem__(self, item):
        if self.use_random:
            return self.generate_data_(self.batch_size, self.n_nodes[0], self.n_depots, self.device, self.scale)
        else:
            n_nodes_id = item // self.n_graphs
            graph_id = item % self.n_graphs
            return self.all_coords[n_nodes_id][graph_id], self.all_depots[n_nodes_id][graph_id]