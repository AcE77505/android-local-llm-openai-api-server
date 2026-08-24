#!/bin/bash
export PATH="$PATH:/c/Android/platform-tools"
curl -s -N --max-time 200 -X POST http://127.0.0.1:9090/v1/chat/completions \
  -H "Authorization: Bearer sk-caf586a8cae695584d2f0907b77be96257bb63c8554a59f5" \
  -H "Content-Type: application/json" \
  -d '{"model":"x","messages":[{"role":"user","content":"2+2=?"}],"max_tokens":60,"temperature":0,"stream":true}' \
  2>&1 | head -25
