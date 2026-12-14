"""CPU-side checks; actual CUDA, MuJoCo and VLM smoke tests are separate."""
import numpy as np
from .teacher import parse_answer
from .dynamic_frm import compile_candidate,reward

def main():
    y,a,b=parse_answer("#decision#: B\nA: [0, 0.2, 0.3]\nB: [0.4,0.6,1]")
    assert y==1 and a.shape==b.shape==(3,)
    assert parse_answer("#decision#: -1") is None
    try: parse_answer("#decision#: B\nA: [0,0,2]\nB: [0,0,1]")
    except ValueError: pass
    else: raise AssertionError("invalid scores accepted")
    fn,code=compile_candidate("import numpy as np\ndef reward_function(observation, action, target_pos):\n    r = -np.linalg.norm(observation[:3]-target_pos)\n    return r, {}")
    assert reward(fn,np.zeros(3),np.zeros(4),np.zeros(3))==0
    try: compile_candidate("def reward_function(observation, action, target_pos):\n    return __import__('os').system('echo unsafe'), {}")
    except ValueError: pass
    else: raise AssertionError("unsafe code accepted")
    print("CPU checks passed; no claim of GPU/VLM success.")
if __name__=="__main__": main()
