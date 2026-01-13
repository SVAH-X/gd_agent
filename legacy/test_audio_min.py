# test_audio_live.py
import time
import numpy as np
from legacy.env import AudioDetectorConfig, DeathCompleteAudioDetector

def rms(x):
    return float(np.sqrt(np.mean(x.astype(np.float32)**2) + 1e-12))

def main():
    cfg = AudioDetectorConfig()
    # If you know the loopback index, hardcode it.
    # cfg.device = 14

    det = DeathCompleteAudioDetector(cfg)
    det.start()
    print("Audio detector started. Now play GD and die/complete. Ctrl+C to stop.\n")

    try:
        while True:
            # Grab last 1.2s to confirm audio and inspect peaks.
            x = det.buf.get_last(int(cfg.sr * 1.2))
            v = rms(x)

            # Temporary: sliding max correlation over last 0.8s (rough but OK).
            win = x[-int(cfg.sr * 0.8):]
            n_t = det.n_t
            hop = int(cfg.sr * 0.01)  # 10ms hop
            best_d = -1.0
            best_c = -1.0
            for i in range(0, len(win) - n_t, hop):
                seg = win[i:i+n_t]
                cd = float((seg - seg.mean()).dot(det.death_t) / ((seg.std() + 1e-8) * n_t))
                cc = float((seg - seg.mean()).dot(det.comp_t) / ((seg.std() + 1e-8) * n_t))
                if cd > best_d: best_d = cd
                if cc > best_c: best_c = cc

            print(f"rms={v:.4f}  best_corr_death≈{best_d:.3f}  best_corr_complete≈{best_c:.3f}")
            time.sleep(0.05)

    except KeyboardInterrupt:
        pass
    finally:
        det.stop()
        print("Stopped.")

if __name__ == "__main__":
    main()
