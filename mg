#!/usr/bin/env bash
# music-gen server control.
#
#   ./mg start       start the gallery server
#   ./mg stop        stop the server and the ACE worker (frees model memory)
#   ./mg restart
#   ./mg status
#   ./mg log         follow the server log
#   ./mg install     start automatically at login / after a reboot (macOS LaunchAgent)
#   ./mg uninstall   remove the automatic start
#
# Settings come from musicgen.local.env (not in git), e.g.
#   MUSICGEN_HOST=<address>      address to listen on, e.g. a VPN address (default 127.0.0.1)
#   MUSICGEN_PORT=8890
#   MUSICGEN_LABEL=net.example.music-gen   LaunchAgent label (default io.github.moiku.music-gen)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT="$PWD"
[[ -f musicgen.local.env ]] && set -a && source musicgen.local.env && set +a
HOST="${MUSICGEN_HOST:-127.0.0.1}"
PORT="${MUSICGEN_PORT:-8890}"
LABEL="${MUSICGEN_LABEL:-io.github.moiku.music-gen}"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
DOMAIN="gui/$(id -u)"
PIDFILE="output/server.pid"
LOG="output/server.log"
URL="http://${HOST}:${PORT}/"
mkdir -p output

installed() { [[ -f "$PLIST" ]]; }
loaded() { launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1; }
launchd_pid() { launchctl print "$DOMAIN/$LABEL" 2>/dev/null | awk '$1 == "pid" && $2 == "=" {print $3}'; }
worker_pids() { pgrep -f "python -m musicgen.worker" || true; }

server_pid() {
    if loaded; then launchd_pid | grep . && return 0 || return 1; fi
    [[ -f "$PIDFILE" ]] || return 1
    local pid; pid="$(cat "$PIDFILE")"
    kill -0 "$pid" 2>/dev/null && ps -p "$pid" -o command= | grep -q "musicgen.server" && echo "$pid"
}

wait_ready() {  # $1 = seconds to wait
    for _ in $(seq 1 $(($1 * 2))); do
        curl -s -o /dev/null "$URL" && return 0
        sleep 0.5
    done
    return 1
}

start() {
    if pid="$(server_pid)"; then echo "すでに起動しています（PID ${pid}）: $URL"; return; fi
    if installed; then
        launchctl bootstrap "$DOMAIN" "$PLIST"
    else
        uv sync -q
        nohup .venv/bin/python -m musicgen.server --host "$HOST" --port "$PORT" >>"$LOG" 2>&1 &
        echo $! >"$PIDFILE"
    fi
    if wait_ready 30; then echo "起動しました: $URL"; else
        echo "起動を確認できませんでした。ログ: $LOG" >&2; tail -5 "$LOG" >&2; exit 1
    fi
}

stop() {
    local stopped=0
    if loaded; then launchctl bootout "$DOMAIN/$LABEL" && stopped=1
    elif pid="$(server_pid)"; then kill "$pid"; stopped=1; fi
    for w in $(worker_pids); do kill "$w"; stopped=1; done
    rm -f "$PIDFILE"
    if [[ $stopped == 1 ]]; then
        sleep 1
        echo "停止しました（AIモデルのメモリも解放）"
        installed && echo "自動起動の設定は残っています。次にログインしたとき（Mac の再起動後など）に、また起動します。"
    else
        echo "起動していません"
    fi
}

status() {
    if pid="$(server_pid)"; then echo "サーバー: 起動中（PID ${pid}） $URL"; else echo "サーバー: 停止"; fi
    if [[ -n "$(worker_pids)" ]]; then echo "AIモデル: 読み込み済み（作成ジョブ用）"; else echo "AIモデル: 停止"; fi
    if installed; then echo "自動起動: 有効（${LABEL}）"; else echo "自動起動: 無効（./mg install で有効にできます）"; fi
}

install() {
    [[ "$(uname)" == "Darwin" ]] || { echo "install は macOS 専用です" >&2; exit 1; }
    uv sync -q
    if [[ -f "$PIDFILE" ]] || pid="$(server_pid)"; then stop; fi
    mkdir -p "$(dirname "$PLIST")"
    cat >"$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>$LABEL</string>
    <key>ProgramArguments</key>
    <array>
        <string>$ROOT/.venv/bin/python</string>
        <string>-m</string>
        <string>musicgen.server</string>
        <string>--host</string>
        <string>$HOST</string>
        <string>--port</string>
        <string>$PORT</string>
    </array>
    <key>WorkingDirectory</key>
    <string>$ROOT</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
    </dict>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>ThrottleInterval</key>
    <integer>10</integer>
    <key>StandardOutPath</key>
    <string>$ROOT/$LOG</string>
    <key>StandardErrorPath</key>
    <string>$ROOT/$LOG</string>
</dict>
</plist>
EOF
    plutil -lint "$PLIST" >/dev/null
    launchctl bootstrap "$DOMAIN" "$PLIST"
    if wait_ready 30; then
        echo "自動起動を有効にしました: $URL"
        echo "Mac を再起動しても、ログインすると自動で起動します（待ち受けるアドレスが使えるようになるまで、10秒おきに再試行します）。"
    else
        echo "登録しましたが、起動を確認できませんでした。ログ: $LOG" >&2; tail -5 "$LOG" >&2; exit 1
    fi
}

uninstall() {
    loaded && launchctl bootout "$DOMAIN/$LABEL"
    for w in $(worker_pids); do kill "$w"; done
    rm -f "$PLIST" "$PIDFILE"
    echo "自動起動を無効にし、停止しました"
}

case "${1:-}" in
    start) start ;;
    stop) stop ;;
    restart) stop; start ;;
    status) status ;;
    log) tail -f "$LOG" ;;
    install) install ;;
    uninstall) uninstall ;;
    *) sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
