"""Real Qwen preferences only. No simulator-return ranking or fallback."""
import os, sys, re, json, base64, time
from pathlib import Path
import numpy as np
from PIL import Image
from io import BytesIO
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1] / "experimentation"
UP = ROOT / "upstream" / "CoRe"
if not (UP / "RRM/reward_model.py").is_file():
    raise RuntimeError("Run vlm_study/setup.sh first.")
for p in (UP, UP/"envs/frm_code", UP/"envs/env_info"):
    sys.path.insert(0, str(p))
os.environ.setdefault("MY_API_KEY", "unused-local")
import RRM.reward_model as rm
from RRM.prompt import env_goal_prompts, analyse_video_prompt, task_init_prompt, task_done_prompt, add_video_prompt, video_question_prompt, get_label_system_prompt, get_label_prompt

def image_part(array):
    b = BytesIO()
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(b, format="PNG")
    return {"type":"image_url", "image_url":{"url":"data:image/png;base64,"+base64.b64encode(b.getvalue()).decode()}}

def text_part(t):
    return {"type":"text","text":t}

# Fixed across all learned-reward arms and resolutions. Only visual evidence.
# Do not force a preference where the evidence is indistinguishable.
PROGRESS_RULES = """Assess task-relevant partial progress, not just visible completion.
When neither clip completes the task, inspect the robot end-effector, relevant
object and goal in each frame. Visible approach, appropriate alignment, grasp,
or contact that enables the specified task can count as preparatory progress.
For button pressing inspect whether the gripper is approaching/aligned above
the button; for hammering inspect approach, grasp and hammer/nail alignment;
for dial turning inspect approach, contact and rotation; for peg insertion
inspect approach, grasp, alignment and insertion. Actual goal-object progress
takes priority over preparation. Do not reward unrelated movement, camera
position, or arbitrary arm motion. Use intermediate scores for observable
preparation, even if the goal object has not moved. Give -1 if the clips
really are equally progressed or there is insufficient visual evidence.
Do not guess or invent movement. The final comparison is still based on
task-relevant progress toward completion."""
PROMPT_PROTOCOL = "visual-progress-v2"

def parse_answer(raw):
    m = re.search(r"(?im)^#decision#:\s*(A|B|-1)\s*$", raw)
    if not m:
        raise ValueError("missing decision")
    if m[1] == "-1":
        return None
    scores = []
    for name in ("A","B"):
        k = re.search(r"(?im)^"+name+r":\s*\[([^\]]+)\]\s*$",raw)
        if not k:
            raise ValueError("missing scores")
        x = np.array([float(v.strip()) for v in k[1].split(",")])
        if x.shape != (3,) or not np.isfinite(x).all() or np.any(x<0) or np.any(x>1):
            raise ValueError("invalid scores")
        scores.append(x)
    return (0 if m[1]=="A" else 1, *scores)

class Teacher:
    def __init__(self, env_name, log_dir, seed=0):
        self.env_name = env_name
        self.task = env_goal_prompts[env_name]
        self.model = os.environ.get("VLM_MODEL","qwen3vl8b")
        endpoint = os.environ.get("VLM_URL","http://127.0.0.1:8000/v1")
        self.client = OpenAI(base_url=endpoint,api_key="local",timeout=180,max_retries=2)
        self.rng = np.random.default_rng(seed)
        self.dir = Path(log_dir)/"vlm_audit"
        self.dir.mkdir(parents=True,exist_ok=True)
        self.n = 0
        self.refs = [np.array(Image.open(UP/"RRM/goal_image"/f"{env_name}-{s}.jpg").convert("RGB")) for s in ("init","done")]

    def chat(self,messages,temperature=0,max_tokens=1200):
        r = self.client.chat.completions.create(model=self.model,messages=messages,temperature=temperature,max_tokens=max_tokens)
        return r.choices[0].message.content or ""

    def compare(self,a,b):
        q = self.n
        self.n += 1
        idx = np.rint(np.linspace(0,len(a)-1,3)).astype(int)
        swapped = bool(self.rng.integers(2))
        aa,bb = (b[idx],a[idx]) if swapped else (a[idx],b[idx])
        parts = [text_part(analyse_video_prompt),text_part(task_init_prompt.format(self.task)),image_part(self.refs[0]),text_part(task_done_prompt),image_part(self.refs[1]),text_part(add_video_prompt)]
        for name,clip in (("A",aa),("B",bb)):
            parts.append(text_part("Start of Video clip "+name))
            for i,frame in enumerate(clip):
                parts.extend([text_part(f"Frame {i+1} of Video clip {name}"),image_part(frame)])
            parts.append(text_part("End of Video clip "+name))
        parts.append(text_part(PROGRESS_RULES))
        parts.append(text_part(video_question_prompt))
        # No state, reward, success flag or oracle-based tie filter enters either request.
        started=time.monotonic()
        raw1 = self.chat([{"role":"user","content":parts}])
        raw2 = self.chat([{"role":"system","content":get_label_system_prompt},{"role":"user","content":get_label_prompt.format(self.task,raw1)+"\n"+PROGRESS_RULES+"\nReturn the exact decision and score format above."}],max_tokens=500)
        record = dict(query=q,protocol=PROMPT_PROTOCOL,model=self.model,task=self.env_name,swapped=swapped,sampled_indices=idx.tolist(),analysis=raw1,response=raw2,seconds=time.monotonic()-started)
        result = None
        try:
            answer = parse_answer(raw2)
            if answer is not None:
                y,wa,wb = answer
                if swapped:
                    y,wa,wb=1-y,wb,wa
                wa,wb = [np.maximum(1e-6,np.interp(np.arange(len(a)),idx,w)).astype(np.float32) for w in (wa,wb)]
                result=(y,wa,wb)
                record.update(label=y,weights_a=wa.tolist(),weights_b=wb.tolist())
            else:
                record["abstain"]="model tie/abstain"
        except ValueError as e:
            record["abstain"]=str(e)
        # Keep the exact sampled visual inputs and raw responses for auditing.
        np.savez_compressed(self.dir/f"{q:05d}.npz",a=aa,b=bb)
        with (self.dir/"queries.jsonl").open("a") as f:
            f.write(json.dumps(record)+"\n")
        return result

class _InitPlaceholder:
    def __init__(self,*a,**k):
        pass

class RealRewardModel(rm.RewardModel):
    def __init__(self,*a,query_seed=0,**k):
        # Upstream constructor otherwise instantiates the Gemini client.
        # It is immediately replaced with the actual local Qwen teacher.
        old=rm.PreAgent
        rm.PreAgent=_InitPlaceholder
        try:
            super().__init__(*a,**k)
        finally:
            rm.PreAgent=old
        self.client=Teacher(self.env_name,self.logdir,query_seed)
        self.n_queries=0
        self.n_labels_kept=0
        self.n_invalid=0

    def get_label(self,sa_t_1,sa_t_2,r_t_1,r_t_2,img_t_1=None,img_t_2=None):
        indices,labels,weights=[],[],[]
        for i,(a,b) in enumerate(zip(img_t_1,img_t_2)):
            self.n_queries+=1
            verdict=self.client.compare(a,b)
            if verdict is None:
                self.n_invalid+=1
                continue
            y,wa,wb=verdict
            indices.append(i);labels.append(y);weights.append([wa,wb])
        k=np.asarray(indices,dtype=int)
        y=np.asarray(labels,dtype=np.int64).reshape(-1,1)
        self.n_labels_kept+=len(k)
        w=np.asarray(weights,dtype=np.float32).reshape(-1,2,self.size_segment)
        # First label field is unused by upstream uniform_sampling; sentinel, NOT oracle.
        return sa_t_1[k],sa_t_2[k],r_t_1[k],r_t_2[k],img_t_1[k],img_t_2[k],np.full_like(y,-1),y,w


    def train_reward(self):
        """Same 32-pair objective and Adam step; accumulate gradients in small chunks.
        No change to preference labels, CE/KL weights or ensemble count."""
        import torch
        import torch.nn.functional as F
        n=self.capacity if self.buffer_full else self.buffer_index
        if not n:
            raise RuntimeError("No real VLM labels")
        order=[np.random.permutation(n) for _ in range(self.de)]
        correct=np.zeros(self.de)
        micro=int(os.environ.get("RRM_MICROBATCH","2"))
        if not 1<=micro<=32:
            raise ValueError("RRM_MICROBATCH must be 1..32")
        for start in range(0,n,self.train_batch_size):
            stop=min(n,start+self.train_batch_size)
            logical=stop-start
            self.opt.zero_grad()
            for member in range(self.de):
                for lo in range(start,stop,micro):
                    ids=order[member][lo:min(lo+micro,stop)]
                    y=torch.as_tensor(self.buffer_label[ids].reshape(-1),dtype=torch.long,device=rm.device)
                    def predict(buf):
                        x=buf[ids].transpose(0,1,4,2,3)
                        x=x.reshape(-1,3,self.image_height,self.image_width).astype(np.float32)/255.0
                        return self.r_hat_member(x,member).view(len(ids),self.size_segment)
                    a,b=predict(self.buffer_seg1),predict(self.buffer_seg2)
                    logits=torch.stack((a.sum(1),b.sum(1)),dim=1)
                    loss=self.CEloss(logits,y)
                    if self.kl_weight:
                        p=torch.as_tensor(self.buffer_score_1[ids],dtype=torch.float32,device=rm.device).softmax(1)
                        q=torch.as_tensor(self.buffer_score_2[ids],dtype=torch.float32,device=rm.device).softmax(1)
                        loss=loss+self.kl_weight*(F.kl_div(a.log_softmax(1),p,reduction="batchmean")+F.kl_div(b.log_softmax(1),q,reduction="batchmean"))
                    (loss*(len(ids)/logical)).backward()
                    correct[member]+=(logits.argmax(1)==y).sum().item()
            self.opt.step()
        return correct/n
