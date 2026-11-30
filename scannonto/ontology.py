"""Cell Ontology parsing, fixed dual-block prototypes, and signed hierarchy weights."""

from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple, Union

import numpy as np


class CellOntology:
    """Cell Ontology graph and fixed structural-semantic prototype manager.

    Loads the Cell Ontology (``cl.obo``) and the prebuilt 2,209-term fixed dual-block
    prototypes (256-D PO2Vec structural block + 768-D PubMedBERT semantic block), and
    constructs the full-ontology signed hierarchy weight matrix W_{y,c}.
    """

    def __init__(
        self,
        obo_path: Union[str, Path],
        prototype_path: Union[str, Path],
        root_id: str = "CL:0000000",
    ) -> None:
        self.obo_path = Path(obo_path)
        self.prototype_path = Path(prototype_path)
        self.root_id = root_id

        # 1. Load prebuilt 2,209-term dual-block prototypes
        with np.load(self.prototype_path, allow_pickle=False) as z:
            self.cl_ids: List[str] = [str(x) for x in z["cl_ids"]]
            self.names: List[str] = [str(x) for x in z["names"]]
            raw_proto = np.asarray(z["prototypes"], dtype=np.float32)

        self.id_to_idx: Dict[str, int] = {cl: i for i, cl in enumerate(self.cl_ids)}
        self.id_to_name: Dict[str, str] = dict(zip(self.cl_ids, self.names))
        self.n_terms: int = len(self.cl_ids)

        # Preserve separate unit-normalized structural and semantic blocks with equal norm weight
        g = raw_proto[:, :256]
        t = raw_proto[:, 256:]
        g_hat = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-8)
        t_hat = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-8)
        self.struct_prototypes: np.ndarray = g_hat.astype(np.float32)
        self.text_prototypes: np.ndarray = t_hat.astype(np.float32)
        self.prototypes: np.ndarray = np.concatenate(
            [g_hat / np.sqrt(2.0), t_hat / np.sqrt(2.0)], axis=1
        ).astype(np.float32)

        # 2. Parse Cell Ontology is_a hierarchy restricted to active candidate terms
        self.parents: Dict[str, Set[str]] = defaultdict(set)
        self.children: Dict[str, Set[str]] = defaultdict(set)
        self.undirected: Dict[str, Set[str]] = defaultdict(set)
        self._parse_obo()

        # 3. Precompute maximum BFS depth L from root
        self.depths: Dict[str, int] = self._bfs_distances(self.root_id, directed_down=False)
        self.max_depth: int = max(self.depths.values()) if self.depths else 12

    def _parse_obo(self) -> None:
        valid = set(self.cl_ids)
        cur_id = None
        is_obsolete = False
        with open(self.obo_path, "r", encoding="utf-8", errors="ignore") as f:
            for raw in f:
                line = raw.strip()
                if line == "[Term]":
                    cur_id = None
                    is_obsolete = False
                elif line == "[Typedef]":
                    cur_id = None
                elif line.startswith("id: "):
                    cur_id = line[4:].strip()
                elif line == "is_obsolete: true":
                    is_obsolete = True
                elif line.startswith("is_a: ") and cur_id is not None and not is_obsolete:
                    parent = line[6:].split("!")[0].strip()
                    if cur_id in valid and parent in valid:
                        self.parents[cur_id].add(parent)
                        self.children[parent].add(cur_id)
                        self.undirected[cur_id].add(parent)
                        self.undirected[parent].add(cur_id)

    def _bfs_distances(self, start: str, directed_down: bool = False) -> Dict[str, int]:
        dist = {start: 0}
        q = deque([start])
        adj = self.children if directed_down else self.undirected
        while q:
            u = q.popleft()
            du = dist[u]
            for v in adj.get(u, ()):
                if v not in dist:
                    dist[v] = du + 1
                    q.append(v)
        return dist

    def get_ancestors(self, term: str) -> Set[str]:
        """Return strict ancestors A(term) along is_a relations."""
        visited: Set[str] = set()
        q = deque(self.parents.get(term, ()))
        while q:
            u = q.popleft()
            if u not in visited:
                visited.add(u)
                q.extend(self.parents.get(u, ()))
        return visited

    def get_descendants(self, term: str) -> Set[str]:
        """Return strict descendants D(term) along is_a relations."""
        visited: Set[str] = set()
        q = deque(self.children.get(term, ()))
        while q:
            u = q.popleft()
            if u not in visited:
                visited.add(u)
                q.extend(self.children.get(u, ()))
        return visited

    def get_lineage(self, term: str) -> Set[str]:
        """Return inclusive lineage set H(term) = A(term) U D(term) U {term}."""
        return self.get_ancestors(term) | self.get_descendants(term) | {term}

    def build_signed_hierarchy_weights(
        self, seen_terms: Sequence[str]
    ) -> Dict[str, np.ndarray]:
        """Construct full-ontology signed weight vectors w_{y,c} over all 2,209 terms.

        For each seen term y and every ontology term c in {1, ..., 2209}:
            w_{y,c} =  L / (1 + d_G(y, c))   if c in H(y)
            w_{y,c} = -L * d_G(y, c)         if c not in H(y)
        where d_G is the shortest-path distance in the undirected is_a graph and
        L is the maximum BFS depth from CL:0000000.
        """
        L = float(self.max_depth)
        weights: Dict[str, np.ndarray] = {}
        for y in seen_terms:
            if y not in self.id_to_idx:
                raise KeyError(f"Term '{y}' not found in Cell Ontology vocabulary.")
            lineage = self.get_lineage(y)
            dists = self._bfs_distances(y, directed_down=False)
            vec = np.empty(self.n_terms, dtype=np.float32)
            for idx, c in enumerate(self.cl_ids):
                d = float(dists.get(c, self.max_depth + 1))
                if c in lineage:
                    vec[idx] = L / (1.0 + d)
                else:
                    vec[idx] = -L * d
            weights[y] = vec
        return weights

    def format_predictions(
        self, scores: np.ndarray, top_k: int = 5
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert (n_cells, 2209) score matrix to Top-k CL IDs and term names."""
        order = np.argsort(-scores, axis=1, kind="stable")[:, :top_k]
        cl_arr = np.asarray(self.cl_ids, dtype=object)
        name_arr = np.asarray(self.names, dtype=object)
        return cl_arr[order], name_arr[order]
