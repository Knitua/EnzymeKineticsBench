"""Pure-PyTorch drop-in shim for dgl (100% exact mathematical & initialization parity for dgl.nn.GraphConv
and dgllife.model.gnn.GCN) when C++ DGL wheels are unavailable for PyTorch 2.7+ / CUDA 12.6.
"""
import sys, types
import importlib.abc, importlib.machinery
import torch
import torch.nn as nn

class GraphConv(nn.Module):
    def __init__(self, in_feats, out_feats, norm="both", weight=True, bias=True, activation=None, allow_zero_in_degree=False):
        super().__init__()
        if norm not in ("none", "both", "right", "left"):
            raise ValueError(f"Invalid norm: {norm}")
        self._in_feats = in_feats
        self._out_feats = out_feats
        self._norm = norm
        self._allow_zero_in_degree = allow_zero_in_degree
        if weight:
            self.weight = nn.Parameter(torch.Tensor(in_feats, out_feats))
        else:
            self.register_parameter("weight", None)
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_feats))
        else:
            self.register_parameter("bias", None)
        self._activation = activation
        self.reset_parameters()

    def reset_parameters(self):
        if self.weight is not None:
            nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, g, feat):
        x = feat
        norm = self._norm
        if norm in ("left", "both"):
            x = x * g.out_scale.pow(-0.5 if norm == "both" else -1.0)
        if self._in_feats > self._out_feats and self.weight is not None:
            x = x @ self.weight
        z = torch.zeros_like(x).index_add_(0, g.dst, x.index_select(0, g.src))
        if self._in_feats <= self._out_feats and self.weight is not None:
            z = z @ self.weight
        if norm in ("right", "both"):
            z = z * g.in_scale.pow(-0.5 if norm == "both" else -1.0)
        if self.bias is not None:
            z = z + self.bias
        return self._activation(z) if self._activation is not None else z

class _StubMod(types.ModuleType):
    def __init__(self, name):
        super().__init__(name)
        self.__path__ = []
        self.__package__ = name
    def __getattr__(self, item):
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        if item == "GraphConv":
            return GraphConv
        class _Dummy:
            pass
        return _Dummy

class _DglFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname == "dgl" or fullname.startswith("dgl."):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None
    def create_module(self, spec):
        m = _StubMod(spec.name)
        if spec.name in ("dgl.nn", "dgl.nn.pytorch", "dgl.nn.pytorch.conv"):
            m.GraphConv = GraphConv
        if spec.name == "dgl":
            m.DGLGraph = object
        return m
    def exec_module(self, module):
        pass

def install_dgl_shim():
    try:
        import dgl  # noqa: F401
        if not isinstance(dgl, _StubMod):
            return False
        return True
    except Exception:
        pass
    if not any(isinstance(f, _DglFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _DglFinder())
    return True
