#!/bin/bash
set -e
# Deploy / Upgrade minimaxh3.battlesc2.top Zero-Traffic Dual-G4 Portal v2 on Aliyun ECS
# Safe & isolated: touches ONLY /root/minimaxh3_portal, /etc/nginx/ssl/minimaxh3.battlesc2.top,
# /etc/nginx/conf.d/minimaxh3.battlesc2.top.conf, and /etc/systemd/system/minimaxh3-portal.service.
# NEVER touches deaddream.battlesc2.top or any other site/service!

PORTAL_DIR="/root/minimaxh3_portal"
SSL_DIR="/etc/nginx/ssl/minimaxh3.battlesc2.top"
NGINX_CONF="/etc/nginx/conf.d/minimaxh3.battlesc2.top.conf"
SERVICE_FILE="/etc/systemd/system/minimaxh3-portal.service"

mkdir -p "$PORTAL_DIR" "$PORTAL_DIR/static" "$SSL_DIR"

if [ -f "$PORTAL_DIR/minimaxh3.battlesc2.top.pem" ] && [ -f "$PORTAL_DIR/minimaxh3.battlesc2.top.key" ]; then
    cp "$PORTAL_DIR/minimaxh3.battlesc2.top.pem" "$SSL_DIR/"
    cp "$PORTAL_DIR/minimaxh3.battlesc2.top.key" "$SSL_DIR/"
    chmod 600 "$SSL_DIR/minimaxh3.battlesc2.top.key"
    echo "[ok] SSL cert deployed to $SSL_DIR"
elif [ -f "$SSL_DIR/minimaxh3.battlesc2.top.pem" ] && [ -f "$SSL_DIR/minimaxh3.battlesc2.top.key" ]; then
    echo "[ok] Preserving existing SSL cert in $SSL_DIR"
else
    echo "[ERROR] Missing SSL cert files in $PORTAL_DIR or $SSL_DIR"
    exit 1
fi

if [ -f "$PORTAL_DIR/minimaxh3.battlesc2.top.conf" ]; then
    cp "$PORTAL_DIR/minimaxh3.battlesc2.top.conf" "$NGINX_CONF"
fi

chmod +x "$PORTAL_DIR/portal_server.py"
if [ -f "$PORTAL_DIR/.studio_token" ]; then
    chmod 600 "$PORTAL_DIR/.studio_token"
fi
if [ -f "$PORTAL_DIR/.portal_secret" ]; then
    chmod 600 "$PORTAL_DIR/.portal_secret"
fi

cat > "$SERVICE_FILE" << 'EOF'
[Unit]
Description=MiniMax-H3 Zero-Traffic Dual-G4 Portal v2 & Keepalive Prober
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory=/root/minimaxh3_portal
ExecStart=/usr/bin/python3 -u /root/minimaxh3_portal/portal_server.py --host 127.0.0.1 --port 8095 --state-file /root/minimaxh3_portal/portal_state.json --static-dir /root/minimaxh3_portal/static
Restart=always
RestartSec=3
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable minimaxh3-portal.service
systemctl restart minimaxh3-portal.service

nginx -t
systemctl reload nginx

sleep 1
echo "=== /api/health ==="
curl -sS http://127.0.0.1:8095/api/health
echo ""
echo "=== /api/cluster/status ==="
curl -sS http://127.0.0.1:8095/api/cluster/status
echo ""
echo "[ok] minimaxh3-portal.service v2 active (hosted_ui + Dual-G4 router) and Nginx reloaded!"
