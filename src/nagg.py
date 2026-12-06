import networkx as nx
import pandas as pd
import numpy as np
import os
# from graph_utils import *
import json
from nscm import *

class NAGG(object):
    """
    Construct an NAGG on top of NSCM
    """
    def __init__(self, nscm, perspective='E'):
        self.B = perspective
        self.nscm = nscm
        self.G = nx.DiGraph()
        if self.B == 'E':
            self.valid_paths = {'E','ER','ERE','ERER'}
        else:
            self.valid_paths = {'R', 'RE','RER','RERE','RERER'}
        self.construct()
    
    def extend(self, P, Q):
        """
        reversed(P[:i])=Q[:i], where Q in Dependency
        """
        lp = len(P)
        i=0
        j=lp-1
        paths = []
        while(i < len(Q) and j >= 0):
            if P[j] == Q[i]:
                path = P[:j]+Q[i:]
                if path in self.valid_paths:
                    paths.append(path)
                i+=1
                j-=1
            else:
                break
        return paths
    
    def add_edges(self, terminal_class, attr, path):
        parents = self.nscm.d_graph.predecessors(f'{terminal_class}.{attr}')
        for parent in parents:
            parent = Variable(parent)
            extends = self.extend(path, parent.path)
            for ext in extends:
                self.G.add_edge(f'{ext}.{parent.attribute}', f'{path}.{attr}')

    def construct(self):
        for path in self.valid_paths:
            if path[-1] == 'E':
                for attr in self.nscm.entity_attributes():
                    self.G.add_node(f'{path}.{attr}')
                    self.add_edges('E', attr, path)
            else:
                for attr in self.nscm.relationship_attributes():
                    self.G.add_node(f'{path}.{attr}')
                    self.add_edges('R', attr, path)
                    
    def is_valid_adjustment(self, X, Y, Z, G):
        Gm = nx.DiGraph(G)
        Gm.remove_edges_from(G.out_edges(X))
        return nx.algorithms.d_separated(Gm, set(X), set(Y), Z)

    def explore_adjustment_set(self, M, explored, X, Y, G, S=set(), L=set()):
        exclude = self.get_exclude_set(X, Y, G)
        # parents of treatment block backdoor, parents of descendants Z
        adjustment = set(G.predecessors(M)) - exclude
        explored.add(M)
        # handle latent variables in adjustment set
        latents = adjustment.intersection(L)
        adjustment = adjustment - latents
        while len(latents) != 0:
            l = latents.pop()
            if l not in explored:
                l_parents = set(G.predecessors(l)) - exclude
                l_children = set(G.successors(l)) - exclude
                l_spouses = set()
                for l_child in l_children:
                    l_spouses = l_spouses.union(set(G.predecessors(l_child)) - exclude)
                explored.add(l)
                l_parents = l_parents.union(l_spouses).union(l_children-S)
                new_latents = L.intersection(l_parents)
                others = l_parents - new_latents
                adjustment = adjustment.union(others)
                latents = latents.union(new_latents) 
        return adjustment, explored

    def get_exclude_set(self, X, Y, G):
        des_X = set()
        des_Y = set()
        for x in X:
            des_X = des_X.union(nx.algorithms.dag.descendants(G, x))
        for y in Y:
            des_Y = des_Y.union(nx.algorithms.dag.descendants(G, y))
        exclude = set(X).union(set(Y)).union(des_X).union(des_Y)
        return exclude

    def cane_adjustment_set(self, X, Y, G, S=set(), L=set(), include=[]):
        """
        Conditional Average Network Effect (CANE) Adjustment set
        """
        explored = set()
        Z = set()
        exclude = self.get_exclude_set(X, Y, G)
        invalid_selections = exclude.intersection(S)
        if len(invalid_selections) > 0:
            print(f"Selection attributes: {invalid_selections} descendant of treatment or outcome")
            return None
        parents = set()
        for T in X:
            parents = parents.union(set(G.predecessors(T)))
            for path in nx.algorithms.simple_paths.all_simple_paths(G, T, Y[0]):
                for M in path[1:]:
                    if M not in explored:
                        adjustment, explored = self.explore_adjustment_set(M, explored, X, Y, G, S, L)
                        Z = Z.union(adjustment)
        """
        W is the approximate minimal adjustment set: Parents of treatment + homogeneous exposure.
        TODO handle when parents fo treatment may involve in confounding later
        """
        W = parents.union(set(include)) - L - exclude
        assert len((W.union(Z)).intersection(exclude)) == 0
        if not self.is_valid_adjustment(X, Y, Z.union(S), G) or not self.is_valid_adjustment(X, Y, W.union(S), G):
            print(f"Found adjustment set W: {Z}")
            print(f"Not valid adjustment set for treatment: {X}, outcome: {Y}")
            return None
        else:
            return W,Z
        
