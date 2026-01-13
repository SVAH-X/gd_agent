# D:\gd_agent\windows_body.py
import socket
import pickle
import struct
import time
import numpy as np

# Import env.py with the correct pointer configuration.
try:
    from env import GeometryDashEnv
except ImportError:
    print("Fatal error: env.py not found. Ensure it is in the same folder as windows_body.py.")
    input("Press Enter to exit...")
    exit()

def send_msg(sock, data):
    msg = pickle.dumps(data)
    sock.sendall(struct.pack('>I', len(msg)) + msg)

def recv_msg(sock):
    try:
        raw_msglen = recvall(sock, 4)
        if not raw_msglen: return None
        msglen = struct.unpack('>I', raw_msglen)[0]
        return pickle.loads(recvall(sock, msglen))
    except Exception:
        return None

def recvall(sock, n):
    data = b''
    while len(data) < n:
        packet = sock.recv(n - len(data))
        if not packet: return None
        data += packet
    return data

def main():
    print("Initializing Windows body (based on env.py)...")
    
    # Initialize environment (starts DXCam and memory).
    try:
        env = GeometryDashEnv()
        print(f"Environment loaded. Base address: {hex(env.base_address) if env.pm else 'not connected'}")
    except Exception as e:
        print(f"Environment init failed: {e}")
        return

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(('0.0.0.0', 5000))
    server.listen(1)
    
    print("Server running (port 5000). Waiting for WSL connection...")

    while True:
        conn, addr = server.accept()
        print(f"Brain connected: {addr}")

        try:
            while True:
                cmd = recv_msg(conn)
                if not cmd: break

                # Reset handling.
                if cmd[0] == 'reset':
                    print("Reset received. Waiting for respawn (X < 50)...")
                    
                    # Perform a standard reset; the first frame may still be a death screen.
                    _ = env.reset()
                    
                    # Wait for respawn via memory reads; reset completes when X returns to start.
                    timeout = time.time() + 5.0 
                    while True:
                        x_pos, _, is_dead, _, is_valid = env._read_memory()
                        
                        # Condition: X back to start and not dead.
                        if is_valid and x_pos < 50 and not is_dead:
                            break
                            
                        if time.time() > timeout:
                            print("Respawn wait timed out (game may be stuck). Forcing continue.")
                            break
                        
                        # Sleep briefly to avoid a busy loop.
                        time.sleep(0.05)
                    
                    # Capture a fresh frame after respawn.
                    raw = env.camera.get_latest_frame()
                    if raw is not None:
                        # Convert to RGB (same as env.step).
                        import cv2
                        obs = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
                        obs = cv2.resize(obs, (128, 128))
                    else:
                        obs = np.zeros((128, 128, 3), dtype=np.uint8)
                    
                    # Send to WSL.
                    send_msg(conn, (obs.tobytes(), obs.shape, {}))
                
                # Step handling.
                elif cmd[0] == 'step':
                    action = cmd[1]
                    
                    # env.step handles input, pacing, memory read, and capture.
                    obs, reward, done, truncated, info = env.step(action)
                    
                    # Send result.
                    send_msg(conn, (obs.tobytes(), obs.shape, reward, done, truncated, info))

        except Exception as e:
            print(f"Connection lost: {e}")
            # On disconnect, release space to avoid stuck input.
            import ctypes
            ctypes.windll.user32.keybd_event(0x20, 0, 0x0002, 0)
            
        finally:
            conn.close()
            print("Waiting for reconnection...")

if __name__ == '__main__':
    main()
    
    
    
