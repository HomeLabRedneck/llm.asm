#!/bin/bash
# Drive a booted PROFILE_MTP image: run three long generations, then pull the
# per-kernel profile lines (PM/PP/PK) out of the captured serial log.
#
# usage: pm_prof_run.sh <api-base-url> <serial-log> <tag>
#   e.g. pm_prof_run.sh http://192.168.1.50:8080 serial.log p110
# Output: prof_<tag>.txt (feed it to pm_an.py together with `nm kernels.o`).
set -u
API=$1; LOG=$2; TAG=$3
ok=0
for i in $(seq 60); do curl -s -m 5 "$API/health" >/dev/null && { ok=1; break; }; sleep 10; done
[ $ok = 1 ] || { echo "API never came up"; exit 1; }
for p in "Write a long story about a lighthouse keeper who finds a map." \
         "Explain in detail how a car engine works, step by step." \
         "Write a long essay on the history of bridges."; do
  curl -s -m 300 "$API/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"q\",\"max_tokens\":1500,\"messages\":[{\"role\":\"user\",\"content\":\"$p\"}]}" >/dev/null
done
sleep 2
tr -d '\033' < "$LOG" | tr -d '\r' > "prof_${TAG}_serial.txt"
grep -a -o 'completions -> [0-9]* tok @ [0-9.]* tok/s' "prof_${TAG}_serial.txt"
grep -a -E '^(PM|PP|PK) ' "prof_${TAG}_serial.txt" > "prof_${TAG}.txt"
echo "PM lines: $(grep -c '^PM' "prof_${TAG}.txt")  PK lines: $(grep -c '^PK' "prof_${TAG}.txt")"
echo "gpu errors: $(grep -a -c 'Exception\|WAIT TIMEOUT' "prof_${TAG}_serial.txt")"
