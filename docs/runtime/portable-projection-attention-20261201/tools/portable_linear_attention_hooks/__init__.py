"""Frozen experiment switches; all work stays inside the GATr library."""
import atexit,json,os
from pathlib import Path

def install(args):
    from gatr.primitives import linear,_packed_projection_adjoint as adj
    from gatr.primitives import _compensated_word_attention as words
    from gatr.primitives import _compensated_attention_kernels as kernels
    mode=os.environ.get('ABGATR_PORTABILITY_PROBE','off')
    linear._PACKED_ADJOINT_ENABLED=adj.ENABLED=mode in ('projection','both')
    words._ROW_PLANAR_WORDS=mode in ('attention','both')
    kernels._RESOURCE_PIPELINE=words._ROW_PLANAR_WORDS
    def save():
        from gatr.primitives import _attention_pipeline as pipeline
        (Path(args.out)/'probe-statistics.json').write_text(json.dumps(dict(mode=mode,projection=dict(adj.COUNTS),word_attention=dict(words.COUNTS),matrices=dict(kernels.PACK_COUNTS),pipeline=dict(pipeline.COUNTS)),indent=2)+'\n')
    atexit.register(save)
