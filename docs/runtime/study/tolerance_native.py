"""Pinned native Qualcomm functions, restored temporarily inside one resident process."""
import ast
import importlib
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

_NATIVE = None
REVISION = '6afc26f'


def build():
    namespaces=[]
    replacements={}
    root=Path(importlib.import_module('gatr').__file__).resolve().parents[1]
    paths=['primitives.linear','primitives.bilinear','primitives.dual',
           'primitives.invariants','primitives.normalization','primitives.attention','layers.linear']
    for path in paths:
        real=importlib.import_module('gatr.'+path)
        filename='gatr/'+path.replace('.','/')+'.py'
        source=subprocess.check_output(['git','show',REVISION+':'+filename],cwd=root,text=True)
        ns={'__name__':'native_'+path.replace('.','_'),'__file__':str(root/filename)}
        exec(compile(source,str(root/filename)+'@'+REVISION,'exec'),ns)
        names={node.name for node in ast.parse(source).body
               if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))}
        for name in names:
            if hasattr(real,name):replacements[id(getattr(real,name))]=ns[name]
        namespaces.append(ns)
    native_class=namespaces[-1]['EquiLinear']
    for ns in namespaces:
        for name,value in list(ns.items()):
            if id(value) in replacements:ns[name]=replacements[id(value)]
    return replacements,native_class.forward,namespaces


def integrate(stack):
    global _NATIVE
    if _NATIVE is None:_NATIVE=build()
    replacements,forward,_=_NATIVE
    from gatr.layers.linear import EquiLinear
    from gatr.utils import fused_cuda
    from src.vascul_aid.models.nn.geometric_algebra import equilinear as local
    from src.vascul_aid.models.architectures import abgatr
    stack.enter_context(patch.object(fused_cuda,'_REQUESTED',frozenset()))
    stack.enter_context(patch.object(abgatr,'_REUSE_ATTENTION_ROUTES',False))
    # Patch imported aliases too. Native function namespaces retain their own functions.
    for name,module in list(sys.modules.items()):
        if module is None or not (name.startswith('gatr') or name.startswith('src.vascul_aid.models')):continue
        for key,value in list(vars(module).items()):
            if id(value) in replacements:
                stack.enter_context(patch.object(module,key,replacements[id(value)]))
    stack.enter_context(patch.object(EquiLinear,'forward',forward))
    stack.enter_context(patch.object(local,'_GATR_FORWARD_WITH_WEIGHT',None))
