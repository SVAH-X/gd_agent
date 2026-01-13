# /mnt/d/gd_agent/wsl_proxy_env.py
import embodied
import numpy as np
import socket
import struct
import pickle
import time

# IP configuration
# Confirm this IP is reachable.
HOST_IP = "172.18.64.1" 
PORT = 5000

class RemoteGeometryDashEnv(embodied.Env):
    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._connected = False
        self._done = True
        self._connect()

    def _connect(self):
        while not self._connected:
            try:
                print(f"[WSL] Connecting to Windows body at {HOST_IP}:{PORT}...")
                self.sock.connect((HOST_IP, PORT))
                self._connected = True
                print("[WSL] Connected.")
            except Exception:
                print("[WSL] Connection failed, retrying in 1s (ensure windows_body.py is running).")
                time.sleep(1)

    @property
    def obs_space(self):
        return {
            'image': embodied.Space(np.uint8, (128, 128, 3)),
            'reward': embodied.Space(np.float32),
            'is_first': embodied.Space(bool),
            'is_last': embodied.Space(bool),
            'is_terminal': embodied.Space(bool),
            # Signal Dreamer to track win state.
            'is_win': embodied.Space(bool),
        }

    @property
    def act_space(self):
        # Keep action as a float vector to match expected shape.
        return {
            'action': embodied.Space(np.float32, (2,)),
            'reset': embodied.Space(bool),
        }

    def step(self, action):
        if action['reset'] or self._done:
            self._done = False
            return self._reset_env()

        # Process action.
        raw_action = np.array(action['action'])
        if raw_action.ndim > 1: raw_action = raw_action.flatten()
        act_val = int(np.argmax(raw_action))
        
        self._send_msg(('step', act_val))
        
        data = self._recv_msg()
        if data is None:
            self._connected = False
            raise ConnectionResetError("Lost connection to Windows")

        # Receive data.
        obs_bytes, shape, reward, done, truncated, info = data
        obs = np.frombuffer(obs_bytes, dtype=np.uint8).reshape(shape)
        
        self._done = done or truncated
        
        # Extract is_win and pass to Dreamer.
        # Default to False if missing.
        is_win = bool(info.get('is_win', False))

        return {
            'image': obs,
            'reward': np.float32(reward),
            'is_first': False,
            'is_last': self._done,
            'is_terminal': done,
            'is_win': is_win,  # Signal to Dreamer.
        }

    def _reset_env(self):
        self._send_msg(('reset',))
        data = self._recv_msg()
        if data is None: raise ConnectionResetError("Lost connection")
        
        obs_bytes, shape, info = data
        obs = np.frombuffer(obs_bytes, dtype=np.uint8).reshape(shape)
        
        return {
            'image': obs,
            'reward': np.float32(0.0),
            'is_first': True,
            'is_last': False,
            'is_terminal': False,
            'is_win': False,  # Reset is never a win.
        }

    def _send_msg(self, data):
        msg = pickle.dumps(data)
        self.sock.sendall(struct.pack('>I', len(msg)) + msg)

    def _recv_msg(self):
        def recvall(n):
            data = b''
            while len(data) < n:
                packet = self.sock.recv(n - len(data))
                if not packet: return None
                data += packet
            return data
        
        raw_msglen = recvall(4)
        if not raw_msglen: return None
        msglen = struct.unpack('>I', raw_msglen)[0]
        payload = recvall(msglen)
        if not payload:
            return None
        return pickle.loads(payload)

    def close(self):
        self.sock.close()
        
        
        
