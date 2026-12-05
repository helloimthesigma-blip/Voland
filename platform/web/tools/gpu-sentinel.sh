#!/bin/bash
# gpu-sentinel.sh - stops test browsers the moment macOS reports a GPU fault.
#
# Why: on 2026-12-04 a test page kept submitting work to the owner's M1
# after its GPU faulted (TOTK's fast-travel shader, macOS 13). The kernel
# logged GPU restarts from 18:08; eleven minutes later WindowServer hung in
# the GPU driver and the owner's whole desktop session was lost (every
# terminal window, every browser tab). The kernel's first restart message
# is the moment to stop.
#
# What it does, for as long as it runs:
#   - follows the kernel log; on any GPU restart ("GPURestart...", "Deny
#     submissions") it stops every TEST browser at once and writes a trip
#     file that keeps the run tools (run-guard.mjs) from starting another
#     browser on this machine until someone looks and runs `clear`;
#   - stops headless test browsers older than VOLAND_TEST_BROWSER_MAX_MIN
#     (default 60) minutes - a forgotten run is how the GPU was hammered;
#   - trips if a test browser process is stuck exiting (state E: wedged in
#     the GPU driver, only a reboot clears it).
# A TEST browser is a process whose executable lives in Playwright's
# browser cache (~/Library/Caches/ms-playwright/). The user's own browsers
# are never touched.
#
# usage: gpu-sentinel.sh start | stop | status | clear | run
#   start   run in the background (no-op when already running)
#   status  exit 0 = running and not tripped, 1 = not running, 2 = tripped
#   clear   lift a trip (refused while test browser processes remain)
#   run     run in the foreground
# Self-test: tools/gpu-sentinel-test.sh.
set -uo pipefail

STATE_DIR="${VOLAND_SENTINEL_DIR:-$HOME/.voland-sentinel}"
PIDFILE="$STATE_DIR/pid"
READY="$STATE_DIR/ready"
TRIP="$STATE_DIR/tripped"
LOG="$STATE_DIR/log"
TEST_BROWSER_PATH="${VOLAND_TEST_BROWSER_PATH:-/Library/Caches/ms-playwright/}"
MAX_MIN="${VOLAND_TEST_BROWSER_MAX_MIN:-60}"
PERIOD_S=2
TERM_GRACE_S=2
READ_POLL_S=2
# The kernel's GPU-restart messages (IOGPUFamily), as logged on 2026-12-04.
# VOLAND_SENTINEL_PREDICATE replaces it for the self-test.
KERNEL_PREDICATE="${VOLAND_SENTINEL_PREDICATE:-process == \"kernel\" AND (eventMessage CONTAINS \"GPURestart\" OR eventMessage CONTAINS \"Deny submissions\")}"

mkdir -p "$STATE_DIR"

# A process and all its descendants.
descendants() {
  local child
  for child in $(ps -A -o pid=,ppid= | awk -v p="$1" '$2 == p {print $1}'); do echo "$child"; descendants "$child"; done
}

# Stops a process and its descendants and waits (up to 3 s) until they are gone.
kill_tree() {
  local pids p _
  pids="$1 $(descendants "$1")"
  kill $pids 2>/dev/null
  for _ in $(seq 1 30); do
    for p in $pids; do kill -0 "$p" 2>/dev/null && break; p=""; done
    [ -z "$p" ] && return 0
    sleep 0.1
  done
  kill -KILL $pids 2>/dev/null
}

note() { echo "$(date '+%F %T') $*" >> "$LOG"; }

# Sleeps that a TERM interrupts (bash runs traps only between commands).
nap() { sleep "$1" & wait $!; }

running_pid() {
  local pid
  pid=$(cat "$PIDFILE" 2>/dev/null) || return 1
  [ -n "$pid" ] && ps -o command= -p "$pid" 2>/dev/null | grep -q "gpu-sentinel" && echo "$pid"
}

# "PID ELAPSED_S STAT HEADLESS" per test browser process. Matched on the
# executable (ps comm: its full path), never on arguments - a command that
# only names the path (this awk, a grep) is not a browser.
test_browsers() {
  local pid age stat
  ps -A -o pid=,etime=,stat=,comm= | TEST_BROWSER_PATH="$TEST_BROWSER_PATH" awk '
    {
      exe = $0; sub(/^ *[0-9]+ +[^ ]+ +[^ ]+ +/, "", exe)
      if (substr(exe, 1, 1) != "/" || !index(exe, ENVIRON["TEST_BROWSER_PATH"])) next
      split($2, a, "-"); days = (length(a) == 2) ? a[1] : 0; t = (length(a) == 2) ? a[2] : a[1]
      n = split(t, p, ":"); s = 0; for (i = 1; i <= n; i++) s = s * 60 + p[i]
      print $1, days * 86400 + s, $3
    }' | while read -r pid age stat; do
      if ps -o args= -p "$pid" 2>/dev/null | grep -q -- "--headless"; then echo "$pid $age $stat 1"; else echo "$pid $age $stat 0"; fi
    done
}

stop_test_browsers() {
  local why="$1" pids
  pids=$(test_browsers | awk '{print $1}')
  [ -z "$pids" ] && { note "stop ($why): no test browsers running"; return 0; }
  note "stop ($why): $(echo $pids)"
  kill -TERM $pids 2>/dev/null
  nap "$TERM_GRACE_S"
  pids=$(test_browsers | awk '{print $1}')
  [ -n "$pids" ] && kill -KILL $pids 2>/dev/null && nap 1
  pids=$(test_browsers | awk '{print $1}')
  if [ -n "$pids" ]; then note "STILL ALIVE after SIGKILL (stuck in the driver?): $(echo $pids)"; return 1; fi
  note "all test browsers gone"
}

trip() {
  local why="$1"
  [ -f "$TRIP" ] || note "TRIPPED: $why"
  echo "$(date '+%F %T') $why" >> "$TRIP"
  stop_test_browsers "trip"
}

# Follows the kernel log while the sentinel ($1) lives; `log` goes with it
# (a reader that outlived the sentinel once left `log` orphaned).
follow_kernel() {
  local parent="$1" fifo="$STATE_DIR/kernel.fifo.$1" logpid line
  rm -f "$fifo"
  mkfifo "$fifo" || return 1
  /usr/bin/log stream --style compact --predicate "$KERNEL_PREDICATE" > "$fifo" 2>&1 &
  logpid=$!
  exec 3< "$fifo"
  while kill -0 "$parent" 2>/dev/null && kill -0 "$logpid" 2>/dev/null; do
    IFS= read -r -t "$READ_POLL_S" line <&3 || continue
    # Log entries only: `log stream` first prints "Filtering the log data
    # using <predicate>", which names the very words matched here.
    case "$line" in
      [0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]\ *) ;;
      *) continue ;;
    esac
    case "$line" in
      *GPURestart*|*"Deny submissions"*) trip "kernel: ${line:0:240}" ;;
    esac
  done
  kill "$logpid" 2>/dev/null
  exec 3<&-
  rm -f "$fifo"
}

run() {
  local other stuck_noted="" pid age stat headless
  other=$(running_pid) && [ "$other" != "$$" ] && { echo "already running: $other"; exit 0; }
  echo $$ > "$PIDFILE"
  rm -f "$READY"
  follower=""
  trap '[ "$(cat "$PIDFILE" 2>/dev/null)" = "$$" ] && rm -f "$PIDFILE" "$READY"; [ -n "$follower" ] && kill_tree "$follower"; note "sentinel stopped (pid $$)"; exit 0' TERM INT HUP
  note "sentinel started (pid $$, max headless ${MAX_MIN} min)"
  while true; do
    if [ -z "$follower" ] || ! kill -0 "$follower" 2>/dev/null; then
      [ -n "$follower" ] && note "kernel log follower ended; restarting it"
      follow_kernel $$ &
      follower=$!
      nap 1
      touch "$READY"
    fi
    while read -r pid age stat headless; do
      [ -z "$pid" ] && continue
      # Tripped: no test browser may run, whoever started it (a launcher
      # that skips run-guard.mjs, a test runner already past its setup).
      if [ -f "$TRIP" ] && [[ "$stat" != *E* ]]; then
        note "tripped: stopping test browser $pid started after the trip"
        kill -TERM "$pid" 2>/dev/null; nap "$TERM_GRACE_S"; kill -KILL "$pid" 2>/dev/null
        continue
      fi
      case "$stat" in
        *E*) [ "$stuck_noted" = "$pid" ] || { stuck_noted="$pid"; trip "test browser $pid stuck exiting (state $stat)"; } ;;
        *) if [ "$headless" = 1 ] && [ "$age" -gt $((MAX_MIN * 60)) ]; then
             note "headless test browser $pid ran $((age / 60)) min > ${MAX_MIN}: stopping it"
             kill -TERM "$pid" 2>/dev/null; nap "$TERM_GRACE_S"; kill -KILL "$pid" 2>/dev/null
           fi ;;
      esac
    done < <(test_browsers)
    nap "$PERIOD_S"
  done
}

case "${1:-status}" in
  run) run ;;
  start)
    if pid=$(running_pid); then echo "gpu-sentinel running (pid $pid)"; exit 0; fi
    # bash reads a script while it runs: the sentinel runs from its own copy,
    # so editing or syncing this file cannot derail the running one.
    cp "$0" "$STATE_DIR/gpu-sentinel-running.sh" && chmod +x "$STATE_DIR/gpu-sentinel-running.sh" || exit 1
    nohup "$STATE_DIR/gpu-sentinel-running.sh" run >/dev/null 2>&1 &
    for _ in $(seq 1 50); do [ -f "$READY" ] && break; sleep 0.1; done
    if pid=$(running_pid) && [ -f "$READY" ]; then echo "gpu-sentinel started (pid $pid)"; else echo "gpu-sentinel failed to start (see $LOG)"; exit 1; fi ;;
  stop)
    pid=$(running_pid) || { echo "gpu-sentinel not running"; exit 0; }
    kill "$pid"
    for _ in $(seq 1 50); do kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
    if kill -0 "$pid" 2>/dev/null; then echo "gpu-sentinel $pid did not stop"; exit 1; fi
    echo "gpu-sentinel stopped" ;;
  status)
    if [ -f "$TRIP" ]; then echo "gpu-sentinel TRIPPED:"; tail -3 "$TRIP"; exit 2; fi
    if pid=$(running_pid); then echo "gpu-sentinel running (pid $pid)"; exit 0; fi
    echo "gpu-sentinel not running"; exit 1 ;;
  clear)
    left=$(test_browsers | awk '{print $1}')
    if [ -n "$left" ]; then echo "refused: test browser processes still alive: $(echo $left)"; exit 1; fi
    [ -f "$TRIP" ] && { note "trip cleared"; mv "$TRIP" "$STATE_DIR/tripped.$(date +%Y%m%d-%H%M%S)"; }
    echo "gpu-sentinel trip cleared" ;;
  *) echo "usage: $0 start|stop|status|clear|run"; exit 64 ;;
esac
