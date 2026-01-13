import time, numpy as np
from legacy.env import LoopbackAudioBuffer, AudioDetectorConfig

cfg = AudioDetectorConfig(device=11)
buf = LoopbackAudioBuffer(cfg)
buf.start()

print("Play some sound now (e.g., open GD/menu) ...")
for _ in range(10):
    x = buf.get_last(int(cfg.sr * 0.2))
    rms = float(np.sqrt(np.mean(x**2) + 1e-12))
    print("rms:", rms)
    time.sleep(0.2)

buf.stop()
