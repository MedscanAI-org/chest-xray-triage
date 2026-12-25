#!/bin/bash
# Installs the MedscanAI web demo on a fresh Ubuntu 24.04 server (run as user ubuntu).
#   bash install.sh base      packages, firewall, Python environment (no secrets needed)
#   bash install.sh secrets   asks for the GitHub token and the demo password (typed hidden),
#                             fetches app.py from the private repository, starts the service
#   bash install.sh https     switches the web server to https://$DOMAIN (after the DNS entry exists)
set -e
DOMAIN=${DOMAIN:-demo.medscanai.de}
REPO=${MEDSCAN_REPO:-MedscanAI-org/medscanai-chest-xray}
APP=/home/ubuntu/medscan

case "$1" in
base)
  sudo apt-get update -q
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-venv caddy
  # Oracle's Ubuntu image rejects everything except SSH in iptables; open web ports.
  for p in 80 443; do
    sudo iptables -C INPUT -p tcp --dport $p -j ACCEPT 2>/dev/null || sudo iptables -I INPUT 5 -p tcp --dport $p -j ACCEPT
  done
  sudo netfilter-persistent save
  mkdir -p $APP
  python3 -m venv $APP/venv
  $APP/venv/bin/pip install -q --upgrade pip
  $APP/venv/bin/pip install -q torch transformers opencv-python-headless numpy gradio
  $APP/venv/bin/python -c "import torch, gradio; print('BASE_OK torch', torch.__version__, 'gradio', gradio.__version__)"
  ;;
secrets)
  read -rsp 'GitHub token (read-only, Contents, medscanai-chest-xray): ' GH_TOKEN; echo
  read -rsp 'Demo password (what testers will type): ' DEMO_PASSWORD; echo
  [ -n "$GH_TOKEN" ] && [ -n "$DEMO_PASSWORD" ] || { echo 'Both values are required.'; exit 1; }
  curl -fsS -H "Authorization: Bearer $GH_TOKEN" -H 'Accept: application/vnd.github.raw+json' \
    "https://api.github.com/repos/$REPO/contents/web-demo/app.py" -o $APP/app.py
  printf 'GH_TOKEN=%s\nDEMO_PASSWORD=%s\nPORT=7860\n' "$GH_TOKEN" "$DEMO_PASSWORD" | sudo tee /etc/medscan.env >/dev/null
  sudo chmod 600 /etc/medscan.env
  unset GH_TOKEN DEMO_PASSWORD
  sudo tee /etc/systemd/system/medscan.service >/dev/null <<EOF
[Unit]
Description=MedscanAI web demo
After=network-online.target
[Service]
User=ubuntu
WorkingDirectory=$APP
EnvironmentFile=/etc/medscan.env
ExecStart=$APP/venv/bin/python $APP/app.py
Restart=on-failure
RestartSec=10
[Install]
WantedBy=multi-user.target
EOF
  sudo systemctl daemon-reload
  sudo systemctl enable --now medscan
  printf ':80 {\n  reverse_proxy 127.0.0.1:7860\n}\n' | sudo tee /etc/caddy/Caddyfile >/dev/null
  sudo systemctl restart caddy
  echo 'SECRETS_OK - service starting (first start downloads the model, 1-2 minutes)'
  ;;
https)
  printf '%s {\n  reverse_proxy 127.0.0.1:7860\n}\n' "$DOMAIN" | sudo tee /etc/caddy/Caddyfile >/dev/null
  sudo systemctl restart caddy
  echo "HTTPS_OK https://$DOMAIN"
  ;;
*) echo 'usage: install.sh base|secrets|https'; exit 1;;
esac
