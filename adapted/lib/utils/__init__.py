try:
    import glog as _glog
except ModuleNotFoundError as exc:
    if exc.name != 'glog':
        raise
    import gc
    import logging as _glog
    import torch
    from .data_utils import *
    from .math_utils import *
    from .matmul_had import *

    def clean():
        gc.collect()
        torch.cuda.empty_cache()
else:
    from .data_utils import *
    from .finetune import *
    from .graph_wrapper import *
    from .lm_eval_adaptor import *
    from .math_utils import *
    from .matmul_had import *
    from .matmul_kron import *
    from .misc import *
    from .model_version import *
    from .shard_model import *
