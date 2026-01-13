import time
import os
from legacy3.env_mem import GeometryDashMemoryEnv

def clear_screen():
    # Cross-platform clear.
    os.system('cls' if os.name == 'nt' else 'clear')

def compare_offsets_dashboard():
    print(">>> Initializing environment...")
    env = GeometryDashMemoryEnv()
    
    base_offset = 0x6A4E68
    pointer_chain = [0x130, 0x10, 0x208, 0xD98, 0x130, 0x10, 0xA90]
    
    x_addr = 0
    while x_addr == 0:
        if env.pm:
            x_addr = env.get_pointer_addr(env.base_address + base_offset, pointer_chain)
        if x_addr == 0:
            print("\r[Waiting] Enter a level...", end="")
            time.sleep(1)
    
    # Candidate offsets: (offset, type, label).
    # Type 0: standard bool (>0 active), Type 1: inverted bool (0 active), Type 2: value.
    candidates = [
        # Standard bool (0->1).
        (-0x367, 0, "Standard -367"),
        (-0x2b0, 0, "Standard -2b0"),
        (-0x2ad, 0, "Standard -2ad"),
        (-0x238, 0, "Standard -238"),
        (-0x118, 0, "Standard -118"),

        # Inverted bool (1->0).
        (-0x4f0, 1, "Inverted -4f0"),
        (-0x368, 1, "Inverted -368"),
        (-0x2aa, 1, "Inverted -2aa"),
        (-0x2a8, 1, "Inverted -2a8"),
        (-0xd1,  1, "Inverted -d1"),
        (-0xcf,  1, "Inverted -cf"),
        (-0x84,  1, "Inverted -84"),
        (-0x67,  1, "Inverted -67"),
        (+0xa8,  1, "Inverted +a8"),

        # Value/unknown.
        (-0x36f, 2, "Value -36f"),
        (-0x36e, 2, "Unknown -36e"),
        (-0x36d, 2, "Unknown -36d"),
        (-0x12b, 2, "Unknown -12b"),
        (-0x12a, 2, "Unknown -12a"),
        (-0x129, 2, "Unknown -129"),
        (-0xf8,  2, "Unknown -f8"),
        (+0x4d,  2, "Value +4d"),
        (+0x4e,  2, "Value +4e"),
        (+0x4f,  2, "Value +4f"),
        (+0x1af, 2, "Value +1af"),
    ]

    print(f"\n[Locked] X base: {hex(x_addr)}")
    print(">>> Final validation dashboard (Ball mode hold test) <<<")
    time.sleep(2)

    try:
        while True:
            # Build output buffer.
            output = []
            output.append("================ Live memory monitor ================")
            output.append(f"{'Offset':<10} | {'Label':<15} | {'Value':<5} | {'State'}")
            output.append("-" * 55)

            active_count = 0

            for offset, c_type, label in candidates:
                try:
                    # Read value.
                    val = env.pm.read_bytes(x_addr + offset, 1)[0]
                    
                    # Determine active state.
                    is_active = False
                    status_str = ".."
                    
                    if c_type == 0:  # Standard bool (>0 active).
                        if val > 0: 
                            is_active = True
                            status_str = "🔴 ON"
                    elif c_type == 1:  # Inverted bool (0 active).
                        if val == 0: 
                            is_active = True
                            status_str = "🔵 ON (Inv)"
                    elif c_type == 2:  # Value type.
                        if val > 0: 
                            is_active = True
                            status_str = f"📈 {val}"

                    # Format offset.
                    hex_off = hex(offset)
                    if offset > 0: hex_off = "+" + hex_off

                    # Highlight active entries.
                    if is_active:
                        active_count += 1
                        output.append(f"\033[92m{hex_off:<10} | {label:<15} | {val:<5} | {status_str} <--- HIT!\033[0m")
                    else:
                        output.append(f"{hex_off:<10} | {label:<15} | {val:<5} | {status_str}")

                except:
                    output.append(f"{hex(offset):<10} | {label:<15} | ERR   | ❌")

            output.append("-" * 55)
            output.append(f"Active count: {active_count}")
            output.append("\nTest guide:")
            output.append("1. Enter a Ball mode level (e.g., Cycles).")
            output.append("2. Hold the mouse button.")
            output.append("3. See which 'candidate' shows a stable 'HIT!' without flicker.")
            output.append("4. See which 'inverted' shows a stable 'HIT!'.")
            
            # Refresh screen.
            clear_screen()
            print("\n".join(output))
            
            # Slow refresh to reduce flicker.
            time.sleep(0.05)
            
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")

if __name__ == "__main__":
    compare_offsets_dashboard()
    
    
    

