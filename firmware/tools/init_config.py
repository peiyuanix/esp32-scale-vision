#!/usr/bin/env python3
"""Generate matching device and host access secrets locally on first build."""
import json
import secrets
from pathlib import Path

root=Path(__file__).resolve().parents[1]
header=root/'local_config.h'
config=root/'local_config.json'
if header.exists() and config.exists():
    raise SystemExit(0)
if header.exists() or config.exists():
    raise SystemExit("One local configuration file is missing; restore it rather than regenerating credentials silently.")
token=secrets.token_hex(24)
password=secrets.token_hex(8)
host='scale-cam-'+secrets.token_hex(2)
def write_private(path,text):
    with open(path,'x', opener=lambda p,flags: __import__('os').open(p,flags,0o600)) as f:
        f.write(text)
write_private(header,f'#pragma once\n#define CAMERA_HOST "{host}"\n#define CAMERA_TOKEN "{token}"\n#define CAMERA_AP_PASSWORD "{password}"\n')
write_private(config,json.dumps({'host':host+'.local','token':token,'setup_ssid':host+'-setup','setup_password':password},indent=2)+'\n')
