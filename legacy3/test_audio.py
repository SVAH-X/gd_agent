from legacy3.env_mem import GeometryDashMemoryEnv
import time
import numpy as np

# Initialize environment.
print("Initializing environment...")
env = GeometryDashMemoryEnv()

print("\n>>> Audio test started <<<")
print("Play level music in the game and watch the volume bar below.")
print("Press Ctrl+C to exit\n")

try:
    while True:
        # Get audio buffer (normalized float32 array).
        audio = env.get_audio_data()
        
        # RMS volume estimate.
        if len(audio) > 0:
            volume = np.sqrt(np.mean(audio**2))
            
            # Render a simple volume bar (scaled for visibility).
            bar_length = int(volume * 50) 
            bar = "█" * bar_length
            
            # Use carriage return to refresh the line in place.
            print(f"\rVolume: |{bar:<50}| Value: {volume:.4f}", end="")
        else:
            print("\r[Warning] No audio data received", end="")
            
        time.sleep(0.05)

except KeyboardInterrupt:
    print("\n\nTest finished.")
    if hasattr(env, 'p'):
        env.p.terminate()
        
        
        
