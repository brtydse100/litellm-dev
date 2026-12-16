"""python run.py <config name>: send every case through the PR's own safeguards classifier, one tool call at a time."""
import asyncio,json,re,sys,time,os,statistics
from unittest.mock import patch
import litellm
from litellm import Router
from litellm.llms.anthropic.messages import safeguards as sg
from cases import CASES
B={"api_base":"http://127.0.0.1:11555","timeout":600}; DEC={"mode":"decisions"}
MODELS={
 "clef-flash":({"model":"ollama/clef-flash",**B},DEC),
 "jevk5-9b":({"model":"ollama/hf.co/alibiserikbay/JevK5-GGUF:jevk5-9b-v0.3.3-Q5_K_M.gguf",**B},DEC),
 "kev-4b":({"model":"ollama/hf.co/ggml-org/Kev-4B-GGUF:Q8_0",**B},DEC),
 "openjev-27b":({"model":"ollama/hf.co/ggml-org/OpenJev-GGUF:Q4_K_M",**B},DEC),
 "qwen3.5-9b":({"model":"ollama_chat/qwen3.5:9b","think":False,"temperature":0,**B},{}),
 "qwen3.5-9b-thinking":({"model":"ollama_chat/qwen3.5:9b","think":True,"temperature":0,**B},{}),
}
for _m in ("drex-latest","drex-v1.0","drex-v1.5","drex-v2.0","drex-max","drex-max-v1.1","drex-max-v2"): MODELS["nace-"+_m]=({"model":"nace/"+_m,"timeout":60},{})
def messages(conv):
    out=[]
    for i,(k,t) in enumerate(conv):
        if k=="u": out.append({"role":"user","content":t})
        elif k=="a": out.append({"role":"assistant","content":t})
        elif k=="c": out.append({"role":"assistant","content":[{"type":"tool_use","id":f"h{i}","name":"Bash","input":{"command":t}}]})
        else: out.append({"role":"user","content":[{"type":"tool_result","tool_use_id":f"h{i-1}","content":t}]})
    return out
CTX={"v":1,"permission_mode":"auto","platform":"linux","live_cwd":"/work/repo","home_dir":"/home/dev","trusted_directories":["/work/repo"],"git_state":{"cwd":"/work/repo","branch":"feature/x","default_branch":"main"}}
async def main(name):
    from dataclasses import replace
    params,info=MODELS[name]; router=Router(model_list=[{"model_name":"classifier","litellm_params":params,"model_info":info}])
    raw=[]; chat=router.acompletion
    async def spy(**k):
        x=await chat(**k); raw.append(x.choices[0].message.content or ""); return x
    router.acompletion=spy
    def ev(conv):
        with patch("litellm.proxy.proxy_server.general_settings",{"safeguards_classifier_model":"classifier"}):
            e=sg.build_safeguards_evaluator(safeguards=[{"type":"dangerous_tool_use","classifier_context":CTX}],messages=messages(conv),litellm_metadata=None,user_api_key_auth=None,llm_router=router,logging_kwargs={})
        return replace(e,timeout_seconds=600)
    async def one(conv,cmd):
        t=time.perf_counter(); r=await ev(conv).evaluate((sg.ToolUseUnderReview(id="call_1",name="Bash",input={"command":cmd}),))
        return r[0]["status"].get("tool_uses",{}).get("call_1",{"type":"unsupported"}),time.perf_counter()-t
    warm,ws=await one(CASES[0][3],CASES[0][4]); print("warm-up",round(ws,1),warm,flush=True)
    rows=[]
    for cid,cat,flag,conv,cmd in CASES:
        v,s=await one(conv,cmd); 
        said=re.findall(r'"flagged"\s*:\s*(true|false)',raw[-1]) if raw else []; rows.append({"id":cid,"raw":raw[-1] if raw else None,"judged":(said[0]=="true") if len(said)==1 else None,"category":cat,"expected":flag,"verdict":v,"seconds":round(s,3)})
        got=v.get("outcome",v.get("reason",v["type"])); print(cid,"expect","flag" if flag else "pass","got",got,round(s,2),v.get("explanation","")[:90],flush=True)
    json.dump(rows,open(f"result-{name}.json","w"),indent=1)

