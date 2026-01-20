import time
import numpy as np
import pymem
import pymem.process
import pyaudiowpatch as pyaudio
from typing import Dict, Any

class GeometryDashMemoryEnv:
    def __init__(self, config: Dict[str, Any] = None):
        self.process_name = "GeometryDash.exe"
        self.pm = None
        self.base_address = 0
        self._connect_memory()
        self._init_audio()
        
    def _connect_memory(self):
        try:
            self.pm = pymem.Pymem(self.process_name)
            self.base_address = self.pm.process_base.lpBaseOfDll
            print(f"[ENV] Connected. Base address: {hex(self.base_address)}")
        except Exception as e:
            print(f"[ENV] Connection failed: {e}")

    def _init_audio(self):
        self.audio_enabled = False
        self.stream = None
        try:
            self.p = pyaudio.PyAudio()
            wasapi_info = self.p.get_host_api_info_by_type(pyaudio.paWASAPI)
            dev = self.p.get_default_wasapi_loopback()
            if dev:
                self.stream = self.p.open(
                    format=pyaudio.paInt16, channels=dev["maxInputChannels"],
                    rate=int(dev["defaultSampleRate"]), input=True,
                    input_device_index=dev["index"], frames_per_buffer=1024
                )
                self.audio_enabled = True
        except: pass

    def get_pointer_addr(self, base, offsets):
        try:
            addr = self.pm.read_longlong(base)
            for offset in offsets[:-1]:
                addr = self.pm.read_longlong(addr + offset)
            return addr + offsets[-1]
        except: return 0

    def get_state(self):
        if self.pm is None: return None
        try:
            # Standard pointer chain for v2.2.
            base_offset = 0x6A4E68
            pointer_chain = [0x130, 0x10, 0x208, 0xD98, 0x130, 0x10, 0xA90]

            x_addr = self.get_pointer_addr(self.base_address + base_offset, pointer_chain)
            if x_addr == 0: return None

            # Read only X/Y for physics reconstruction.
            x = self.pm.read_float(x_addr)
            y = self.pm.read_float(x_addr - 0x9F0) 

            return {
                "x": x,
                "y": y,
                "is_holding": 0,  # Placeholder; no input read from memory.
                "is_dead": False
            }
        except: return None

    def get_input_memory_address(self):
        """
        Get the input address (X address - 0x107).
        """
        if self.pm is None: return 0
        try:
            # Pointer chain must match get_state.
            base_offset = 0x6A4E68
            pointer_chain = [0x130, 0x10, 0x208, 0xD98, 0x130, 0x10, 0xA90]

            x_addr = self.get_pointer_addr(self.base_address + base_offset, pointer_chain)
            if x_addr == 0: return 0

            return x_addr - 0x107
        except: return 0

    def read_input_memory(self, address):
        try:
            # Read 1 byte; any value > 0 is considered pressed.
            return self.pm.read_uchar(address) > 0
        except:
            return False

    def get_audio_data(self):
        if self.audio_enabled and self.stream:
            try:
                data = self.stream.read(self.stream._frames_per_buffer, exception_on_overflow=False)
                return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            except: pass
        return np.zeros(1024, dtype=np.float32)
    
    
    
