#!/bin/bash
# gpu-sentinel-test.sh - checks gpu-sentinel.sh without a GPU fault and
# without real browsers: stand-in "browsers" (a tiny compiled program, one
# that ignores SIGTERM) run from a scratch "browser cache", and a `logger`
# line stands in for the kernel's GPU-restart message. Needs cc.
# usage: tools/gpu-sentinel-test.sh      exit 0 = all checks passed
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SENTINEL="$HERE/gpu-sentinel.sh"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/gpu-sentinel-test.XXXXXX")"
TAG="voland-sentinel-selftest-$$"
export VOLAND_SENTINEL_DIR="$WORK/state"
export VOLAND_TEST_BROWSER_PATH="$WORK/cache/"
# Names the real trigger words, as the real predicate does: `log stream`
# echoes its predicate in a header line, which must not trip the sentinel.
export VOLAND_SENTINEL_PREDICATE="eventMessage CONTAINS \"$TAG\" AND (eventMessage CONTAINS \"GPURestart\" OR eventMessage CONTAINS \"Deny submissions\")"
FAILS=0
STARTED=()

check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; FAILS=$((FAILS + 1)); fi; }
alive() { local p; for p in "$@"; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
wait_gone() { local i; for i in $(seq 1 "$1"); do alive "${@:2}" || return 0; sleep 0.25; done; return 1; }
launch() { "$WORK/cache/$2" "${@:3}" >/dev/null 2>&1 & STARTED+=($!); eval "$1=$!"; }   # launch VAR program args...
# `log` processes following this test's predicate (matched on the
# executable: a grep naming the tag would match its own command line).
followers() {
  local pid
  for pid in $(ps -A -o pid=,comm= | awk '$2 == "/usr/bin/log" {print $1}'); do
    ps -o args= -p "$pid" 2>/dev/null | grep -q -- "$TAG" && echo "$pid"
  done
}
cleanup() {
  "$SENTINEL" stop >/dev/null 2>&1
  local p; for p in "${STARTED[@]:-}"; do [ -n "$p" ] && kill -KILL "$p" 2>/dev/null; done
  rm -rf "$WORK"
}
trap cleanup EXIT

mkdir -p "$WORK/cache"
printf '#include <unistd.h>\nint main(void){for(;;)pause();}\n' > "$WORK/b.c"
printf '#include <signal.h>\n#include <unistd.h>\nint main(void){signal(SIGTERM,SIG_IGN);for(;;)pause();}\n' > "$WORK/stubborn.c"
cc -o "$WORK/cache/browser" "$WORK/b.c" && cc -o "$WORK/cache/stubborn" "$WORK/stubborn.c" || { echo "FAIL cc"; exit 1; }
cp "$WORK/cache/browser" "$WORK/outside"   # same program outside the cache: never a test browser

"$SENTINEL" status >/dev/null; check "not running before start (status 1)" '[ $? -eq 1 ]'
"$SENTINEL" start >/dev/null; check "start" '"$SENTINEL" status >/dev/null'
first=$(cat "$VOLAND_SENTINEL_DIR/pid")
check "the sentinel runs from its own copy (edits to the script cannot derail it)" 'ps -o args= -p $first | grep -qF "$VOLAND_SENTINEL_DIR/gpu-sentinel-running.sh"'
sleep 2; "$SENTINEL" status >/dev/null; check "starting does not trip (the log header names the trigger words)" '[ $? -eq 0 ]'
"$SENTINEL" start >/dev/null; check "second start reuses the running sentinel" '[ "$(cat "$VOLAND_SENTINEL_DIR/pid")" = "$first" ]'

launch b1 browser --headless; launch b2 stubborn --type=gpu-process; "$WORK/outside" & other=$!; STARTED+=($other)
sleep 1
check "test browsers seen alive" 'alive $b1 && alive $b2'
"$SENTINEL" clear >/dev/null; check "clear refused while test browsers run" '[ $? -ne 0 ]'
logger "$TAG GPURestartSignaled stampIdx=0 (self-test)"
wait_gone 40 "$b1" "$b2"; check "kernel GPU restart stops every test browser, SIGTERM-proof ones too, within 10 s" '! alive $b1 $b2'
check "a process outside the test cache is never touched" 'alive $other'
"$SENTINEL" status >/dev/null; check "tripped (status 2)" '[ $? -eq 2 ]'
check "no false 'still alive' (the matcher is not matching itself)" '! grep -q "STILL ALIVE" "$VOLAND_SENTINEL_DIR/log"'
launch b3 browser; wait_gone 40 "$b3"; check "tripped: a test browser started after the trip is stopped too, headed or not" '! alive $b3'
"$SENTINEL" clear >/dev/null; check "clear once none run" '"$SENTINEL" status >/dev/null'

logger "$TAG Deny submissions/ignore app[Google Chrome fo] with 2 GPURestarts (self-test)"
sleep 3; "$SENTINEL" status >/dev/null; check "'Deny submissions' trips too" '[ $? -eq 2 ]'
"$SENTINEL" clear >/dev/null

"$SENTINEL" stop >/dev/null
check "stop: sentinel gone" '! kill -0 $first 2>/dev/null'
check "stop: no kernel-log follower left" '[ -z "$(followers)" ]'

VOLAND_TEST_BROWSER_MAX_MIN=0 "$SENTINEL" start >/dev/null
launch b4 browser --headless; launch b5 browser
sleep 1   # elapsed > 0 min x 60 once ps shows 1 s
wait_gone 40 "$b4"; check "a headless test browser past the age limit is stopped" '! alive $b4'
check "a headed test browser (a person playing) has no age limit" 'alive $b5'
"$SENTINEL" stop >/dev/null

echo "$FAILS failure(s)"
[ "$FAILS" -eq 0 ]
