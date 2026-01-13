# wh_pyaudio_diag.py
import time
import numpy as np
import pyaudiowpatch as pyaudio

def list_devices(p):
    print("=== PyAudioWASAPI devices ===")
    for i in range(p.get_device_count()):
        info = p.get_device_info_by_index(i)
        name = info.get("name", "")
        host = p.get_host_api_info_by_index(info["hostApi"]).get("name", "")
        is_loop = info.get("isLoopbackDevice", False)
        mi = int(info.get("maxInputChannels", 0) or 0)
        mo = int(info.get("maxOutputChannels", 0) or 0)
        sr = info.get("defaultSampleRate", None)
        print(f"{i:>2} | {host:<14} | loop={is_loop!s:<5} | in:{mi:<2} out:{mo:<2} | sr:{sr} | {name}")

def find_default_speaker_loopback(p):
    # Get WASAPI default output device.
    wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
    default_out = wasapi["defaultOutputDevice"]
    out_info = p.get_device_info_by_index(default_out)
    out_name = out_info["name"]

    # Find matching loopback device (name includes output, isLoopbackDevice=True).
    best = None
    for i in range(p.get_device_count()):
        info = p.get_device_info_by_index(i)
        if info.get("hostApi") != wasapi["index"]:
            continue
        if not info.get("isLoopbackDevice", False):
            continue
        if out_name.lower() in info.get("name", "").lower():
            best = i
            break

    return default_out, out_name, best

def main():
    p = pyaudio.PyAudio()
    try:
        list_devices(p)

        default_out, out_name, loop_dev = find_default_speaker_loopback(p)
        print("\n=== default WASAPI output ===")
        print("default_out_index:", default_out)
        print("default_out_name :", out_name)
        print("matched_loopback :", loop_dev)

        if loop_dev is None:
            print("\nCould not find loopback device for the default speaker.")
            print("This usually means the driver/endpoint does not expose loopback, or the device name does not match.")
            print("Find the row with loop=True in the list above and set its index to loop_dev.")
            return

        info = p.get_device_info_by_index(loop_dev)
        ch = min(2, int(info.get("maxInputChannels", 1) or 1))
        rate = int(info.get("defaultSampleRate", 48000) or 48000)

        print("\n=== recording 5s from loopback ===")
        print(f"loop_dev={loop_dev}, ch={ch}, rate={rate}")
        stream = p.open(
            format=pyaudio.paFloat32,
            channels=ch,
            rate=rate,
            input=True,
            input_device_index=loop_dev,
            frames_per_buffer=1024,
        )

        t0 = time.time()
        all_samples = []
        while time.time() - t0 < 5.0:
            data = stream.read(1024, exception_on_overflow=False)
            x = np.frombuffer(data, dtype=np.float32)
            if ch > 1:
                x = x.reshape(-1, ch).mean(axis=1)
            all_samples.append(x)

        stream.stop_stream()
        stream.close()

        y = np.concatenate(all_samples)
        rms = float(np.sqrt(np.mean(y * y) + 1e-12))
        peak = float(np.max(np.abs(y)) + 0.0)
        nonzero = float(np.mean(np.abs(y) > 1e-6))
        print(f"rms={rms:.6g}, peak={peak:.6g}, nonzero_ratio={nonzero:.3f}")
        print("If music is playing, this should be clearly > 1e-3 and peak should not be near 0.")

    finally:
        p.terminate()

if __name__ == "__main__":
    main()
