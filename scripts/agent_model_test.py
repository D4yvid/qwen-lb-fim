"""Quick quality and speed test of a local agentic model on an OpenAI-compatible server.

Usage: python3 scripts/agent_model_test.py <base_url> <label> [model]
Writes runs/agent-test/<label>/<task>.md and prints a summary table.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

BASE, LABEL = sys.argv[1].rstrip("/"), sys.argv[2]
MODEL = sys.argv[3] if len(sys.argv) > 3 else "local"
OUT = Path("runs/agent-test") / LABEL
OUT.mkdir(parents=True, exist_ok=True)

TOOLS = [
    {"type": "function", "function": {
        "name": "read", "description": "Read a file. Returns its content.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "edit", "description": "Replace old_text with new_text in a file. old_text must occur once.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}},
            "required": ["path", "old_text", "new_text"]}}},
    {"type": "function", "function": {
        "name": "bash", "description": "Run a shell command. Returns stdout and stderr.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]

ROUTER = '''defmodule ShopWeb.Router do
  use ShopWeb, :router

  pipeline :api do
    plug :accepts, ["json"]
  end

  scope "/api", ShopWeb do
    pipe_through :api
    get "/products", ProductController, :index
  end
end
'''

TASKS = {
    "phoenix_route": "In a Phoenix 1.7 app, write a JSON controller action `show` for ProductController that loads a product by id with `Shop.Catalog.get_product!/1` and renders it, plus the router line. Only code, short.",
    "ecto_migration": "Write an Ecto migration that creates an `orders` table with: user_id (references users, on_delete: delete_all), total_cents (integer, not null), status (string, default \"pending\"), timestamps. Add an index on user_id and status.",
    "go_helper": "Write a Go function `ToSnakeCase(s string) string` that converts CamelCase and camelCase to snake_case, handling acronyms like `HTTPServer` -> `http_server`. Include a table-driven test.",
    "ts_refactor": "Refactor this TypeScript to be clearer, keep behavior, use Drizzle:\n```ts\nexport async function getUsers(db:any, active:any){ let r = await db.select().from(users); let out=[]; for(let i=0;i<r.length;i++){ if(active==true){ if(r[i].active) out.push({id:r[i].id,name:r[i].firstName+' '+r[i].lastName}) } else { out.push({id:r[i].id,name:r[i].firstName+' '+r[i].lastName}) } } return out }\n```",
    "explain_migration": "Explain briefly what this Prisma migration does and one risk:\n```sql\nALTER TABLE \"User\" ADD COLUMN \"email_verified\" BOOLEAN NOT NULL DEFAULT false;\nCREATE UNIQUE INDEX \"User_email_key\" ON \"User\"(\"email\");\nALTER TABLE \"Post\" DROP COLUMN \"legacy_slug\";\n```",
}


def chat(messages, tools=None, max_tokens=1024):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0.2}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.load(r)
    dt = time.time() - t
    n = resp.get("usage", {}).get("completion_tokens", 0)
    tps = resp.get("timings", {}).get("predicted_per_second") or (n / dt if dt else 0)
    return resp["choices"][0]["message"], n, dt, tps


rows = []
for name, prompt in TASKS.items():
    msg, n, dt, tps = chat([{"role": "user", "content": prompt}])
    (OUT / f"{name}.md").write_text(f"# {name}\n\n{prompt}\n\n---\n\n{msg.get('content') or ''}\n")
    rows.append((name, n, dt, tps, "-"))

# Tool calling: one step of an agent loop. The model must call read first, then edit with a valid old_text.
sys_msg = {"role": "system", "content": "You are a coding agent. Use the tools to change files. Do not guess file contents."}
user = {"role": "user", "content": "Add a `get \"/products/:id\", ProductController, :show` route to lib/shop_web/router.ex."}
msg, n, dt, tps = chat([sys_msg, user], tools=TOOLS)
calls = msg.get("tool_calls") or []
step1 = calls[0]["function"] if calls else None
ok1 = bool(step1) and step1["name"] == "read" and "router.ex" in json.loads(step1["arguments"]).get("path", "")
ok2 = False
log = [f"step1: {json.dumps(step1)}"]
if ok1:
    msgs = [sys_msg, user, {"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls},
            {"role": "tool", "tool_call_id": calls[0].get("id", "0"), "content": ROUTER}]
    msg2, n2, dt2, tps2 = chat(msgs, tools=TOOLS)
    calls2 = msg2.get("tool_calls") or []
    step2 = calls2[0]["function"] if calls2 else None
    log.append(f"step2: {json.dumps(step2)}")
    if step2 and step2["name"] == "edit":
        a = json.loads(step2["arguments"])
        new = ROUTER.replace(a.get("old_text", "\0"), a.get("new_text", ""), 1) if ROUTER.count(a.get("old_text", "\0")) == 1 else None
        ok2 = bool(new) and 'get "/products/:id", ProductController, :show' in new
        log.append(f"result:\n{new}")
    n, dt = n + n2, dt + dt2
(OUT / "tool_call.md").write_text("# tool_call\n\n" + "\n\n".join(log) + "\n")
rows.append(("tool_call (read -> edit)", n, dt, tps, f"read {'ok' if ok1 else 'FAIL'}, edit {'ok' if ok2 else 'FAIL'}"))

print(f"\n{LABEL}")
print(f"{'task':28} {'tokens':>6} {'secs':>6} {'tok/s':>6}  check")
for name, n, dt, tps, chk in rows:
    print(f"{name:28} {n:6d} {dt:6.1f} {tps:6.1f}  {chk}")
