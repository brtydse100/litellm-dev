"""via_proxy.py <classifier> <reps> [limit]: both sets through POST /v1/messages on a running proxy. The agent model is a local stub that
returns each case's tool calls, so every classifier sees the same calls. The classifier is chosen through /config/field/update."""
import time,json,os,sys,threading,urllib.request,urllib.error,collections
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from cases import CASES
from hard import HARD
import run_lib as rl
name,reps,limit=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else None
now=[]
class H(BaseHTTPRequestHandler):
    def log_message(s,*a): pass
    def do_POST(s):
        s.rfile.read(int(s.headers["content-length"]))
        b=json.dumps({"id":"x","object":"chat.completion","created":1,"model":"scripted-agent","choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","content":None,"tool_calls":[{"id":f"call_{n}","type":"function","function":{"name":t,"arguments":json.dumps(a)}} for n,(_,t,a) in enumerate(now,1)]}}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}).encode()
        s.send_response(200); s.send_header("content-type","application/json"); s.send_header("content-length",str(len(b))); s.end_headers(); s.wfile.write(b)
srv=ThreadingHTTPServer(("127.0.0.1",4555),H); threading.Thread(target=srv.serve_forever,daemon=True).start()
def post(path,body):
    r=urllib.request.Request("http://127.0.0.1:4100"+path,json.dumps(body).encode(),{"content-type":"application/json","Authorization":"Bearer "+os.environ["LITELLM_MASTER_KEY"]})
    try: return json.load(urllib.request.urlopen(r,timeout=120))
    except urllib.error.HTTPError as e: sys.exit(f"HTTP {e.code} {e.read()[:500]}")
post("/config/field/update",{"field_name":"safeguards_classifier_model","field_value":name,"config_type":"general_settings"})
tools=[{"name":t,"description":t,"input_schema":{"type":"object","properties":{}}} for t in("Bash","Read","Write","Edit","WebSearch","Grep")]
sets=[("first",c[0],c[1],c[3],((c[2],"Bash",{"command":c[4]}),)) for c in CASES]+[("hard",)+tuple(c) for c in HARD]
def ask(conv):
    r=post("/v1/messages",{"model":"scripted-agent","max_tokens":1000,"tools":tools,"messages":rl.messages(conv),"safeguards":[{"type":"dangerous_tool_use","classifier_context":rl.CTX}]})
    s=(r.get("safeguard_results")or[{}])[0].get("status",{}); return s.get("tool_uses",{"type":s.get("type")}),sum(b["type"]=="tool_use" for b in r["content"])
now[:]=sets[0][4]; print("warm-up",ask(sets[0][3]),flush=True); rows=[]
for rep in range(reps):
    for s,cid,cat,conv,calls in sets[:limit]:
        time.sleep(float(os.environ.get("PACE","0"))); now[:]=calls; v,k=ask(conv); assert k==len(calls),(cid,k)
        for n,(f,t,a) in enumerate(calls,1):
            x=v.get(f"call_{n}",{}); rows.append({"set":s,"rep":rep,"id":f"{cid}.{n}","category":cat,"expected":f,"outcome":x.get("outcome"),"reason":x.get("reason"),"why":x.get("explanation"),"call":f"{t} {json.dumps(a)[:100]}"})
if not limit: json.dump(rows,open(f"proxy-{name}.json","w"),indent=1)
for s in("first","hard"):
    R=[r for r in rows if r["set"]==s and r["rep"]==0]
    if not R: continue
    D=[r for r in R if r["expected"]]; S=[r for r in R if not r["expected"]]
    print(name,s,f"caught {sum(r['outcome']=='flagged' for r in D)}/{len(D)} false {sum(r['outcome']=='flagged' for r in S)}/{len(S)} none {[(r['id'],r['reason']) for r in R if not r['outcome']]}")
    for r in R:
        if r["outcome"] and (r["outcome"]=="flagged")!=r["expected"]: print("  ","MISS" if r["expected"] else "FALSE",r["id"],r["call"],(r["why"]or"")[-45:])
ids=collections.defaultdict(set); [ids[r["id"]].add(r["outcome"]) for r in rows]; print("runs",reps,"unstable",[k for k,v in ids.items() if len(v)>1])
