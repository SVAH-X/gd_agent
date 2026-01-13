import time
import sys
import os
from legacy3.env_mem import GeometryDashMemoryEnv

def check_latch_dashboard():
    print(">>> Initializing environment...")
    env = GeometryDashMemoryEnv()
    
    # Resolve X coordinate anchor.
    base_offset = 0x6A4E68
    pointer_chain = [0x130, 0x10, 0x208, 0xD98, 0x130, 0x10, 0xA90]
    
    x_addr = 0
    while x_addr == 0:
        if env.pm:
            x_addr = env.get_pointer_addr(env.base_address + base_offset, pointer_chain)
        if x_addr == 0:
            print("\r[Waiting] Enter a level...", end="")
            time.sleep(1)

    print(f"\n[Locked] X base: {hex(x_addr)}")
    print(">>> High-frequency latch monitor (no flicker) <<<")
    print("Note: this script captures very short signals so it does not miss a single frame.")
    time.sleep(1)

    # Target inverted-bool addresses.
    targets = [
        (-0x108, "Inverted Bool A (-0x108)"),
        (-0xf4, "Inverted Bool B (-0xf4)")
    ]
    
    # Track whether each address fired during the last display window.
    latched_states = {offset: False for offset, _ in targets}
    raw_values = {offset: 0 for offset, _ in targets}

    last_draw_time = time.time()
    
    # Clear screen once.
    os.system('cls' if os.name == 'nt' else 'clear')

    try:
        while True:
            # High-frequency read (no sleep).
            for off, _ in targets:
                try:
                    val = env.pm.read_bytes(x_addr + off, 1)[0]
                    raw_values[off] = val
                    # Latch any nonzero value until the next refresh.
                    if val > 0:
                        latched_states[off] = True
                except:
                    pass

            # Refresh display every 0.1s to avoid flicker.
            if time.time() - last_draw_time > 0.1:
                # Move cursor to top-left (no clear).
                sys.stdout.write("\033[H")
                
                print("================ Live signal capture ================")
                print(f"{'Offset':<10} | {'Label':<15} | {'Instant':<6} | {'State (latched)'}")
                print("-" * 55)

                for off, label in targets:
                    is_hit = latched_states[off]
                    val = raw_values[off]
                    
                    state_icon = "🔴 HIT!" if is_hit else "⚪ ... "
                    
                    # Highlight hits.
                    if is_hit:
                        print(f"\033[92m{hex(off):<10} | {label:<15} | {val:<6} | {state_icon}\033[0m")
                    else:
                        print(f"{hex(off):<10} | {label:<15} | {val:<6} | {state_icon}")

                print("-" * 55)
                print("Tip: try clicking on the ground to toggle gravity.")
                print("     If 'HIT!' lights up, the address is correct; the signal is just too short.")
                
                # Reset latches for the next cycle.
                for k in latched_states:
                    latched_states[k] = False
                
                last_draw_time = time.time()

    except KeyboardInterrupt:
        print("\nMonitoring stopped.")

if __name__ == "__main__":
    check_latch_dashboard()
    
    
    

