from legacy3.env_mem import GeometryDashMemoryEnv
import time

# Initialize environment.
env = GeometryDashMemoryEnv()

print("\n" + "="*50)
print("Reading the real memory address of X...")
print("Enter a level so the X coordinate has a value.")
print("="*50 + "\n")

while True:
    # Manually resolve the pointer and print it.
    if env.pm:
        try:
            # Pointer config from env_mem.py.
            base_offset = 0x6A4E68
            pointer_chain = [0x130, 0x10, 0x208, 0xD98, 0x130, 0x10, 0xA90]
            
            # Compute address.
            x_addr = env.get_pointer_addr(env.base_address + base_offset, pointer_chain)
            
            if x_addr != 0:
                # Read value to verify.
                val = env.pm.read_float(x_addr)
                
                # Print current address.
                print(f"\rCurrent X address: {hex(x_addr)} (value: {val:.1f})", end="")
            else:
                print("\r[Searching] Pointer is null...", end="")
                
        except Exception:
            pass
    
    time.sleep(0.1)
    
    
    
