#!/usr/bin/env python3
"""Authenticate to the ESP32 camera, request individual frames, save locally."""
import argparse
import datetime as dt
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from image_utils import parse_pgm, png_bytes

ROOT=Path(__file__).resolve().parents[1]

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError("Camera returned a redirect; refusing to forward the access token")

def request(path, host=None, *, max_bytes=200000, timeout=15, method="GET"):
    config=json.loads((ROOT/'local_config.json').read_text())
    hostname=host or config['host']
    if '://' in hostname or '/' in hostname:
        raise ValueError("Supply a hostname or IP address, not a URL")
    url=f"http://{hostname}/{path.lstrip('/')}"
    req=urllib.request.Request(url,headers={"Authorization":"Bearer "+config['token']},method=method)
    # No external proxy: this camera is a LAN-only device.
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with opener.open(req,timeout=timeout) as response:
        payload=response.read(max_bytes+1)
    if len(payload)>max_bytes:
        raise ValueError("Camera response exceeded the expected size")
    return payload

def status(host=None):
    return json.loads(request('status',host))

def capture(host=None, label=None, output=None):
    data=request('capture.pgm',host)
    w,h,pixels=parse_pgm(data)
    if (w,h)!=(320,240):
        raise ValueError(f"Unexpected image dimensions: {w}x{h}")
    now=dt.datetime.now(dt.timezone.utc)
    out=Path(output) if output else ROOT/'captures'
    out.mkdir(parents=True,exist_ok=True)
    stem=now.strftime('%Y%m%dT%H%M%S.%fZ')
    file=out/(stem+'.pgm')
    file.write_bytes(data)
    file.with_suffix('.png').write_bytes(png_bytes(w,h,pixels))
    with (out/'samples.jsonl').open('a') as f:
        f.write(json.dumps({'file':file.name,'preview':file.with_suffix('.png').name,'utc':now.isoformat(),'label':label,'width':w,'height':h,'source':'real'},ensure_ascii=False)+'\n')
    return file

def resolutions(host=None):
    return json.loads(request('resolutions',host))

def jpeg(host=None, output=None, size=None):
    route='capture.jpg'
    if size is not None:
        route+='?'+urllib.parse.urlencode({'size':size})
    data=request(route,host,max_bytes=3*1024*1024,timeout=30)
    if not (data.startswith(b'\xff\xd8') and data.endswith(b'\xff\xd9')):
        raise ValueError("Camera did not return a complete JPEG")
    out=Path(output) if output else ROOT/'captures'
    out.mkdir(parents=True,exist_ok=True)
    stem=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    file=out/(stem+'.jpg')
    file.write_bytes(data)
    return file

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--host',help='Override mDNS hostname with the device LAN IP')
    sub=p.add_subparsers(dest='cmd',required=True)
    sub.add_parser('status')
    sub.add_parser('resolutions',help='List JPEG sizes advertised by the connected camera')
    sub.add_parser("trial",help="Read the board's inference and queue status")
    sub.add_parser("selftest",help="Run the two baked-in self-test fixtures")
    sub.add_parser("enable",help="Enable automatic recognition after self-test")
    sub.add_parser("disable",help="Disable automatic recognition")
    sub.add_parser("sample",help="Run one inference capture (and upload if configured)")
    c=sub.add_parser('capture')
    c.add_argument('--label',help='Known display reading/state, not inferred')
    j=sub.add_parser('jpeg',help='Capture a JPEG at the selected sensor resolution')
    j.add_argument('--size',help='JPEG dimensions as WIDTHxHEIGHT (default 1600x1200)')
    for command in (c,j):
        command.add_argument('--count',type=int,default=1)
        command.add_argument('--interval',type=float,default=1)
        command.add_argument('--output')
    a=p.parse_args()
    if a.cmd=='status':
        print(json.dumps(status(a.host),indent=2)); return
    if a.cmd=='resolutions':
        print('\n'.join(resolutions(a.host))); return
    if a.cmd == "trial":
        print(json.dumps(json.loads(request("trial", a.host)), indent=2)); return
    actions = {"selftest": "selftest=1", "enable": "enable=1", "disable": "enable=0", "sample": "capture=1"}
    if a.cmd in actions:
        response = request("trial?" + actions[a.cmd], a.host, timeout=60, method="POST")
        print(json.dumps(json.loads(response), indent=2)); return
    if not 1<=a.count<=100 or not 0.2<=a.interval<=300:
        p.error('count must be 1–100 and interval 0.2–300 seconds')
    for i in range(a.count):
        if a.cmd=='jpeg':
            file=jpeg(a.host,a.output,a.size)
        else:
            file=capture(a.host,a.label,a.output)
        print(file,flush=True)
        if i+1<a.count: time.sleep(a.interval)
if __name__=='__main__': main()
