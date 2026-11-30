"""
probe_hosted_agents.py - ONE probe of Anthropic's hosted agents ("Managed Agents", beta) on your own account.

Answers three questions, each from a real call (results go to the printed report and to scratch_probe/):
 1. Is the beta enabled for this key? (an agent, an environment and a session can be created; otherwise the exact error is printed and the probe stops)
 2. What does the session's container offer? CPU count, memory, Python version, whether a CPU build of PyTorch installs under
    "limited" networking with package managers allowed, and how long the fixed tiny training (tools/probe_tiny_train.py) takes there.
 3. What does the session cost for that? (the session's reported usage and list cost)

Rules it keeps: at most ONE agent, ONE environment, ONE session, each named "buildday-probe" (their ids are saved in
scratch_probe/probe_ids.json, so a second run reuses them instead of creating more); the session has a hard budget of 2 US dollars;
networking "limited" with package managers allowed and no other host; the web tools are off; NO project data and no dataset is sent -
the only thing the agent receives is the text of probe_tiny_train.py. Nothing is deleted or archived afterwards.

Run (the key reaches only this process):
  ./local_key.sh .venv/bin/python tools/probe_hosted_agents.py
"""
import json
import os
import time

import anthropic

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "scratch_probe")
MODEL = "claude-opus-5-5"
NAME = "buildday-probe"
BUDGET_CENTS = "200"                   # 2 US dollars, minor units as the API wants it
MAX_WAIT_SECONDS = 900                 # wall-clock stop for the whole session, whatever the stream does

TASK = """Please run these checks inside your sandbox and print the facts. Use bash. Be brief, do not explain.
1. Print: number of CPUs (nproc), memory (free -m), python3 --version, uname -m, free disk space (df -h /).
2. Install a CPU build of PyTorch with:  pip install torch --index-url https://download.pytorch.org/whl/cpu
   (give it at most 10 minutes). If that is refused or fails, print the exact error text, then try  pip install torch  once
   (also at most 10 minutes) and print how it ended. Print how long the install took in seconds.
3. Save the script below as /tmp/probe_train.py and run it with python3 (twice in a row, so the second run is warm). Print its output.
4. End with a block of lines starting with FACTS: cpus=, mem_total_mb=, python=, torch_installed=yes/no, torch_source=cpu-index/pypi/none,
   install_seconds=, epoch1_seconds_run1=, epoch2_seconds_run1=, epoch1_seconds_run2=, epoch2_seconds_run2=, and any error text.

Script:
```python
""" + open(os.path.join(HERE, "probe_tiny_train.py")).read() + "```\n"


def log_event(handle, event):
    handle.write(json.dumps(event.model_dump(mode="json"), default=str) + "\n")
    handle.flush()


def main():
    os.makedirs(OUT, exist_ok=True)
    client = anthropic.Anthropic()        # key from the environment of this one process
    ids_path = os.path.join(OUT, "probe_ids.json")
    ids = json.load(open(ids_path)) if os.path.exists(ids_path) else {}
    try:
        if "environment" not in ids:
            environment = client.beta.environments.create(
                name=NAME, config={"type": "cloud", "networking": {"type": "limited", "allow_package_managers": True, "allow_mcp_servers": False}})
            ids["environment"] = environment.id
            json.dump(ids, open(ids_path, "w"), indent=1)
        print("environment", ids["environment"])
        if "agent" not in ids:
            agent = client.beta.agents.create(
                name=NAME, model=MODEL,
                system="You run short technical checks in your sandbox with bash and report the facts. No project data is involved.",
                tools=[{"type": "agent_toolset_20260401",
                        "default_config": {"enabled": True, "permission_policy": {"type": "always_allow"}},   # isolated sandbox, no data, no secrets
                        "configs": [{"name": "web_fetch", "enabled": False}, {"name": "web_search", "enabled": False}]}])
            ids["agent"], ids["agent_version"] = agent.id, agent.version
            json.dump(ids, open(ids_path, "w"), indent=1)
        print("agent", ids["agent"])
        if "session" not in ids:
            session = client.beta.sessions.create(
                agent={"type": "agent", "id": ids["agent"], "version": ids["agent_version"]}, environment_id=ids["environment"], title=NAME,
                budget={"type": "limit", "max_list_cost": {"amount": BUDGET_CENTS, "currency": "USD"}})
            ids["session"] = session.id
            json.dump(ids, open(ids_path, "w"), indent=1)
        print("session", ids["session"])
    except (anthropic.PermissionDeniedError, anthropic.NotFoundError, anthropic.BadRequestError, anthropic.AuthenticationError) as error:
        print(f"CREATE FAILED ({type(error).__name__}, HTTP {error.status_code}): {error.message}")
        json.dump({**ids, "create_error": f"{type(error).__name__} {error.status_code}: {error.message}"}, open(ids_path, "w"), indent=1)
        return

    # --- run: open the stream first, then send the one user message ---
    started = time.monotonic()
    with open(os.path.join(OUT, "events.jsonl"), "a") as handle:
        done = False
        sent = False
        while not done and time.monotonic() - started < MAX_WAIT_SECONDS:
            with client.beta.sessions.events.stream(session_id=ids["session"]) as stream:
                if not sent:
                    client.beta.sessions.events.send(session_id=ids["session"],
                                                     events=[{"type": "user.message", "content": [{"type": "text", "text": TASK}]}])
                    sent = True
                for event in stream:
                    log_event(handle, event)
                    if event.type == "agent.message":
                        print("".join(b.text for b in event.content if b.type == "text"))
                    elif event.type in ("agent.tool_use",):
                        print(f"[tool {getattr(event, 'name', '')}]")
                    elif event.type == "session.error":
                        print("SESSION ERROR:", event)
                    if event.type == "session.status_terminated":
                        done = True
                        break
                    if event.type == "session.status_idle":
                        reason = getattr(event.stop_reason, "type", None)
                        if reason == "requires_action":
                            continue
                        done = True
                        print("idle, stop reason:", reason)
                        break
                    if time.monotonic() - started > MAX_WAIT_SECONDS:
                        break
            time.sleep(2)
            status = client.beta.sessions.retrieve(session_id=ids["session"]).status      # post-idle race: confirm it is really idle
            if done and status == "running":
                done = False

    session = client.beta.sessions.retrieve(session_id=ids["session"])
    report = {"status": session.status, "usage": session.usage.model_dump(mode="json") if session.usage else None,
              "stats": session.stats.model_dump(mode="json") if session.stats else None, "wall_seconds": round(time.monotonic() - started, 1)}
    json.dump(report, open(os.path.join(OUT, "session_report.json"), "w"), indent=1)
    print("SESSION REPORT", json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
