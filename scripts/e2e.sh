#!/usr/bin/env bash
# End-to-end checks against a running stack. Used by .github/workflows/integration-e2e.yml and by hand:
#
#   scripts/e2e.sh                        # http://localhost  (docker compose up -d --build first)
#   scripts/e2e.sh http://<EC2-IP>        # the live deployment
#   CHECK_FRONTEND=0 scripts/e2e.sh http://127.0.0.1:8080   # API only (no nginx in front)
#
# Exit status is non-zero if any assertion fails, so a pipeline can block deployment on it.
set -uo pipefail

BASE="${1:-http://localhost}"
CHECK_FRONTEND="${CHECK_FRONTEND:-1}"
API="$BASE/api"
PASS=0; FAIL=0
JSON=(-H 'Content-Type: application/json')

ok()   { PASS=$((PASS+1)); printf '  \033[32mPASS\033[0m %s\n' "$1"; }
bad()  { FAIL=$((FAIL+1)); printf '  \033[31mFAIL\033[0m %s\n         %s\n' "$1" "${2:-}"; }
check(){ # check "name" expected actual
  if [ "$2" = "$3" ]; then ok "$1"; else bad "$1" "expected '$2', got '$3'"; fi
}
code() { curl -s -o /dev/null -w '%{http_code}' "$@"; }
jget() { python3 -c "import sys,json
d=json.load(sys.stdin)
for k in sys.argv[1].split('.'):
    d=d[int(k)] if isinstance(d,list) else d[k]
print(d)" "$1" 2>/dev/null; }

echo "E2E against $BASE"

# wait for the stack (up to ~120 s)
for _ in $(seq 1 60); do
  [ "$(code "$API/health")" = "200" ] && break
  sleep 2
done

echo "1. Service health"
H=$(curl -s "$API/health")
check "PHP API health status" "ok" "$(echo "$H" | jget status)"
check "ML model loaded behind PHP" "True" "$(echo "$H" | jget ml.model_loaded)"
if [ "$CHECK_FRONTEND" = "1" ]; then
  check "frontend serves the Angular app" "200" "$(code "$BASE/")"
  curl -s "$BASE/" | grep -q '<app-root' && ok "index.html contains <app-root>" || bad "index.html contains <app-root>"
  check "SPA deep link falls back to index.html" "200" "$(code "$BASE/catalog")"
fi

echo "2. Registration and login"
EMAIL="e2e-$(date +%s)-$RANDOM@example.com"
check "register -> 201" "201" "$(code -X POST "$API/auth/register" "${JSON[@]}" -d "{\"email\":\"$EMAIL\",\"name\":\"E2E\",\"password\":\"e2e-password\"}")"
check "duplicate register -> 409" "409" "$(code -X POST "$API/auth/register" "${JSON[@]}" -d "{\"email\":\"$EMAIL\",\"name\":\"E2E\",\"password\":\"e2e-password\"}")"
check "weak password -> 422" "422" "$(code -X POST "$API/auth/register" "${JSON[@]}" -d '{"email":"x@y.co","name":"X","password":"short"}')"
check "wrong password -> 401" "401" "$(code -X POST "$API/auth/login" "${JSON[@]}" -d "{\"email\":\"$EMAIL\",\"password\":\"wrong-password\"}")"
TOKEN=$(curl -s -X POST "$API/auth/login" "${JSON[@]}" -d "{\"email\":\"$EMAIL\",\"password\":\"e2e-password\"}" | jget token)
check "login returns a 64-char token" "64" "${#TOKEN}"
AUTH=(-H "Authorization: Bearer $TOKEN")
check "GET /auth/me with token -> 200" "200" "$(code "${AUTH[@]}" "$API/auth/me")"
check "GET /auth/me without token -> 401" "401" "$(code "$API/auth/me")"

echo "3. Catalogue (record listing and details)"
LIST=$(curl -s "$API/events?limit=3")
[ "$(echo "$LIST" | jget total)" -ge 1 ] 2>/dev/null && ok "catalogue lists events" || bad "catalogue lists events" "$LIST"
EVT=$(echo "$LIST" | jget items.0.id)
DETAIL=$(curl -s "$API/events/$EVT")
check "event detail has 50 sensor readings" "50" "$(echo "$DETAIL" | python3 -c 'import sys,json;print(len(json.load(sys.stdin)["event"]["features"]))' 2>/dev/null)"
check "unknown event -> 404" "404" "$(code "$API/events/evt-does-not-exist")"

echo "4. Research model through PHP (baseline vs dropout-trained)"
OFFLINE='["ParticleID_0","ParticleID_16","ParticleID_2","ParticleID_1","ParticleID_31"]'
CMP=$(curl -s -X POST "$API/compare" "${JSON[@]}" -d "{\"event_id\":\"$EVT\",\"offline\":$OFFLINE}")
check "compare reports 5 sensors offline" "5" "$(echo "$CMP" | jget n_offline)"
echo "$CMP" | python3 -c '
import sys, json
m = json.load(sys.stdin)["models"]
for k in ("baseline", "robust"):
    for s in ("intact", "degraded"):
        p = m[k][s]["probability_signal"]
        assert 0.0 <= p <= 1.0, (k, s, p)
' 2>/dev/null && ok "baseline and robust return valid probabilities" || bad "baseline and robust return valid probabilities" "$CMP"
check "unknown sensor name -> 422" "422" "$(code -X POST "$API/compare" "${JSON[@]}" -d "{\"event_id\":\"$EVT\",\"offline\":[\"nope\"]}")"

echo "5. Result submission"
check "submit without login -> 401" "401" "$(code -X POST "$API/submissions" "${JSON[@]}" -d "{\"event_id\":\"$EVT\"}")"
SUB=$(curl -s -X POST "$API/submissions" "${AUTH[@]}" "${JSON[@]}" -d "{\"event_id\":\"$EVT\",\"offline\":$OFFLINE}")
SID=$(echo "$SUB" | jget id)
[ -n "$SID" ] && [ "$SID" -ge 1 ] 2>/dev/null && ok "submission stored (id $SID)" || bad "submission stored" "$SUB"
HIST=$(curl -s "${AUTH[@]}" "$API/submissions")
echo "$HIST" | python3 -c "import sys,json;d=json.load(sys.stdin);assert any(i['id']==$SID for i in d['items'])" 2>/dev/null \
  && ok "submission appears in the user's history" || bad "submission appears in the user's history" "$HIST"

echo "6. Logout"
check "logout -> 204" "204" "$(code -X POST "${AUTH[@]}" "$API/auth/logout")"
check "token revoked -> 401" "401" "$(code "${AUTH[@]}" "$API/auth/me")"

echo
echo "Result: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
