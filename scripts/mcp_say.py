import json, sys, urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
    "params": {"name": "haru_say",
               "arguments": {"text": sys.argv[1] if len(sys.argv) > 1 else "今天天气不错呢，要不要一起出去走走呀？"}}},
    ensure_ascii=False).encode('utf-8')
req = urllib.request.Request('http://127.0.0.1:27420/mcp', data=payload,
    headers={'Content-Type': 'application/json'})
with opener.open(req, timeout=30) as resp:
    print(resp.status, resp.read().decode('utf-8', 'replace')[:600])
