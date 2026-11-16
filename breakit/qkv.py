import os, sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch; torch.set_num_threads(2)
from tools.assumption_reach import _derive
from tensor_engine import validate
for name in sys.argv[1:]:
    d, opt, s, um = _derive("corpus:" + name)
    r = validate.dense_gradient_support(um)
    print(name, r)
