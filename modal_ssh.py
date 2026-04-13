import subprocess
import time
from pathlib import Path

import modal

WANDB_API_KEY_FILE = Path.home() / ".wandb_api_key"

app = modal.App()

model_vol = modal.Volume.from_name("slime-models", create_if_missing=True)
data_vol = modal.Volume.from_name("slime-data", create_if_missing=True)

LOCAL_SLIME_DIR = Path(__file__).parent

image = (
    modal.Image.from_registry("slimerl/slime:latest")
    .apt_install("openssh-server")
    .run_commands("mkdir /run/sshd")
    .add_local_file("/Users/saileshwarkarthik/.ssh/id_rsa.pub", "/root/.ssh/authorized_keys", copy=True)
    .add_local_file(str(WANDB_API_KEY_FILE), "/root/.wandb_api_key", copy=True)
    .add_local_file(
        LOCAL_SLIME_DIR / "scripts/low_precision/run-qwen2.5-0.5b-fp8.sh",
        "/root/slime/scripts/low_precision/run-qwen2.5-0.5b-fp8.sh",
    )
)

@app.function(
    image=image, 
    gpu="H100:1", 
    timeout=7200, 
    volumes={
        "/root/models": model_vol,
        "/root/data": data_vol,
    },
)
def run_slime():
    import os
    with open("/root/.wandb_api_key") as f:
        os.environ["WANDB_KEY"] = f.read().strip()
    subprocess.Popen(["/usr/sbin/sshd", "-D", "-e"])
    with modal.forward(port=22, unencrypted=True) as tunnel:
        hostname, port = tunnel.tcp_socket
        connection_cmd = f"ssh -p {port} root@{hostname}"
        print(f"SSH into container using: {connection_cmd}")
        time.sleep(7200)
