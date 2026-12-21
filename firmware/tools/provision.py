#!/usr/bin/env python3
"""Configure NVS Wi-Fi credentials over USB UART; password is never logged."""
import argparse
import getpass
import json
import os
import select
import termios
import time

def open_serial(port):
    fd=os.open(port,os.O_RDWR|os.O_NOCTTY|os.O_NONBLOCK)
    a=termios.tcgetattr(fd)
    a[0]=a[1]=a[3]=0
    a[2]=termios.CS8|termios.CREAD|termios.CLOCAL
    a[4]=a[5]=termios.B115200
    a[6][termios.VMIN]=0
    a[6][termios.VTIME]=1
    termios.tcsetattr(fd,termios.TCSANOW,a)
    return fd

def receive(fd,seconds,check):
    end=time.monotonic()+seconds; pending=b''
    while time.monotonic()<end:
        if not select.select([fd],[],[],0.5)[0]: continue
        pending+=os.read(fd,4096)
        while b'\n' in pending:
            line,pending=pending.split(b'\n',1)
            text=line.decode('utf-8','replace').strip()
            result=check(text)
            if result is not None: return result
    return None

def parse_status(line):
    if line.startswith('{'):
        try:
            st=json.loads(line)
            if 'camera_ok' in st: return st
        except json.JSONDecodeError: pass
    return None

def main():
    p=argparse.ArgumentParser();p.add_argument('port');p.add_argument('--status-only',action='store_true');a=p.parse_args()
    fd=open_serial(a.port)
    try:
        time.sleep(2)
        os.write(fd,b'\nSTATUS\n')
        state=receive(fd,15,parse_status)
        if state is None: raise SystemExit('No diagnostic response; check flash and UART connection.')
        print(json.dumps(state,indent=2),flush=True)
        if a.status_only: return
        ssid=input('2.4 GHz Wi-Fi SSID: ')
        password=getpass.getpass('Wi-Fi password (hidden): ')
        if not ssid or any(c in ssid+password for c in '\t\n\r'):
            raise SystemExit('Invalid Wi-Fi credentials')
        os.write(fd,('WIFI\t'+ssid+'\t'+password+'\n').encode())
        if not receive(fd,5,lambda x: True if 'settings saved' in x else None):
            raise SystemExit('Device did not acknowledge saving Wi-Fi settings')
        deadline=time.monotonic()+45
        while time.monotonic()<deadline:
            os.write(fd,b'\nSTATUS\n')
            state=receive(fd,3,parse_status)
            if state and state.get('wifi_connected'):
                print(json.dumps(state,indent=2))
                return
            time.sleep(1)
        raise SystemExit('Wi-Fi connection not confirmed; use the protected setup AP or rerun provisioning.')
    finally: os.close(fd)
if __name__=='__main__': main()
