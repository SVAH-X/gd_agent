import time
import numpy as np
import pymem
import pymem.process
import pyaudiowpatch as pyaudio
from typing import Dict, Any

class GeometryDashMemoryEnv:
    def __init__(self, config: Dict[str, Any] = None):
        self.cfg = config if config is not None else {}
        self.process_name = "GeometryDash.exe"
        self.pm = None
        self.base_address = 0
        
        # Connect to game memory.
        self._connect_memory()
        
        # Initialize audio.
        self._init_audio()
        
    def _connect_memory(self):
        try:
            self.pm = pymem.Pymem(self.process_name)
            self.base_address = self.pm.process_base.lpBaseOfDll
            print(f"[ENV_MEM] Memory connected. Base address: {hex(self.base_address)}")
        except Exception as e:
            print(f"[ENV_MEM] Connection failed: {e}")
            self.pm = None

    def _init_audio(self):
        self.audio_enabled = False
        self.stream = None
        try:
            self.p = pyaudio.PyAudio()
            wasapi_info = self.p.get_host_api_info_by_type(pyaudio.paWASAPI)
            try:
                dev = self.p.get_default_wasapi_loopback()
            except OSError:
                dev = None
                for i in range(self.p.get_device_count()):
                    info = self.p.get_device_info_by_index(i)
                    if info["hostApi"] == wasapi_info["index"] and info["isLoopbackDevice"]:
                        dev = info
                        break
            
            if dev:
                print(f"[ENV_MEM] Locked audio device: {dev['name']}")
                self.stream = self.p.open(
                    format=pyaudio.paInt16,
                    channels=dev["maxInputChannels"],
                    rate=int(dev["defaultSampleRate"]),
                    input=True,
                    input_device_index=dev["index"],
                    frames_per_buffer=1024
                )
                self.audio_enabled = True
            else:
                pass
        except Exception as e:
            self.audio_enabled = False

    def get_pointer_addr(self, base, offsets):
        try:
            addr = self.pm.read_longlong(base)
            for offset in offsets[:-1]:
                addr = self.pm.read_longlong(addr + offset)
            return addr + offsets[-1]
        except Exception:
            return 0

    def get_input_address(self):
        """Return the input variable address without reading the value."""
        if self.pm is None: return 0
        try:
            base_offset = 0x6A4E68
            pointer_chain = [0x130, 0x10, 0x208, 0xD98, 0x130, 0x10, 0xA90]
            
            x_addr = self.get_pointer_addr(self.base_address + base_offset, pointer_chain)
            if x_addr == 0: return 0
            
            return x_addr - 0x107
        except Exception:
            return 0

    def get_dual_input_addresses(self):
        """
        Return two key input addresses:
        1. Primary (-0x107): stable address for most cases.
        2. Secondary (-0xf4): inverted signal for Ball ground toggles.
        """
        if self.pm is None: return 0, 0
        try:
            base_offset = 0x6A4E68
            pointer_chain = [0x130, 0x10, 0x208, 0xD98, 0x130, 0x10, 0xA90]
            
            x_addr = self.get_pointer_addr(self.base_address + base_offset, pointer_chain)
            if x_addr == 0: return 0, 0
            
            addr_1 = x_addr - 0x107
            addr_2 = x_addr - 0xf4
            
            return addr_1, addr_2
        except Exception:
            return 0, 0

    def get_state(self):
        if self.pm is None: return None
        try:
            base_offset = 0x6A4E68
            pointer_chain = [0x130, 0x10, 0x208, 0xD98, 0x130, 0x10, 0xA90]

            x_addr = self.get_pointer_addr(self.base_address + base_offset, pointer_chain)
            if x_addr == 0: return None

            x = self.pm.read_float(x_addr)
            y = self.pm.read_float(x_addr - 0x9F0)

            # Use the most stable input address (cluster C, -0x107).
            is_holding = 0
            try:
                # Read only this stable address.
                val = self.pm.read_bytes(x_addr - 0x107, 1)[0]
                is_holding = 1 if val > 0 else 0
            except:
                pass

            is_dead = False

            return {
                "x": x,
                "y": y,
                "is_holding": is_holding,
                "is_dead": is_dead
            }

        except Exception:
            return None

    def get_audio_data(self):
        if self.audio_enabled and self.stream:
            try:
                data = self.stream.read(self.stream._frames_per_buffer, exception_on_overflow=False)
                return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            except Exception:
                pass
        return np.zeros(1024, dtype=np.float32)




