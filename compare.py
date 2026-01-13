import pymem
import pymem.process
import time
import os

# Configuration
GAME_PROCESS = "GeometryDash.exe"

# X coordinate pointer chain (must match env.py).
POINTER_BASE_OFFSET = 0x6A4E68
POINTER_CHAIN_X = [0x130, 0x10, 0x208, 0xD98, 0x130, 0x10, 0xA90]

# Candidate offsets to test.
CANDIDATES = [
    (-0x980,  "Candidate A"),
    (-0x364,  "Candidate B"),
    (-0x118,  "Candidate C (near X)"),  # Close to X; prioritize this one.
    (-0x66,   "Candidate D (closest)"),  # Closest to X; top priority.
    (0x310,   "Candidate E"),
    (0x1c30,  "Candidate F"),
]

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def get_pointer_addr(pm, base, offsets):
    try:
        addr = pm.read_longlong(base)
        for offset in offsets[:-1]:
            addr = pm.read_longlong(addr + offset)
        return addr + offsets[-1]
    except:
        return 0

def main():
    print(">>> Connecting to game memory...")
    try:
        pm = pymem.Pymem(GAME_PROCESS)
        base_address = pymem.process.module_from_name(
            pm.process_handle, GAME_PROCESS
        ).lpBaseOfDll
        print("Connected.")
    except Exception as e:
        print(f"Connection failed: {e}")
        return

    print(">>> Locking X anchor...")
    x_addr = 0
    while x_addr == 0:
        x_addr = get_pointer_addr(pm, base_address + POINTER_BASE_OFFSET, POINTER_CHAIN_X)
        if x_addr == 0:
            print("\r[Waiting] Enter a level...", end="")
            time.sleep(1)
    
    print(f"\nAnchor locked: {hex(x_addr)}")
    print(">>> Starting WIN state monitor <<<")
    time.sleep(1)

    try:
        while True:
            # Re-resolve the anchor in case the level reset moved it.
            curr_x_addr = get_pointer_addr(pm, base_address + POINTER_BASE_OFFSET, POINTER_CHAIN_X)
            
            output = []
            output.append("================ Win state monitor ================")
            output.append(f"{'Offset':<12} | {'Label':<15} | {'Value':<5} | {'State'}")
            output.append("-" * 60)

            if curr_x_addr == 0:
                output.append("Pointer lost (possibly in menu)...")
            else:
                active_count = 0
                for offset, label in CANDIDATES:
                    try:
                        val = pm.read_uchar(curr_x_addr + offset)
                        
                        hex_off = hex(offset)
                        if offset > 0: hex_off = "+" + hex_off
                        
                        # Status mapping: 1 = Win, 0 = Playing.
                        status_str = ".."
                        is_win = False
                        
                        if val == 1:
                            status_str = "🏆 WIN!"
                            is_win = True
                        elif val == 0:
                            status_str = "🎮 Play"
                        else:
                            status_str = f"❓ {val}"

                        if is_win:
                            active_count += 1
                            output.append(f"\033[92m{hex_off:<12} | {label:<15} | {val:<5} | {status_str} <--- HIT!\033[0m")
                        else:
                            output.append(f"{hex_off:<12} | {label:<15} | {val:<5} | {status_str}")

                    except:
                        output.append(f"{hex(offset):<12} | {label:<15} | ERR   | ❌")

                output.append("-" * 60)
                if active_count > 0:
                    output.append(f"Detected {active_count} addresses triggering win state.")
                else:
                    output.append("Waiting for win...")

            clear_screen()
            print("\n".join(output))
            print("\nTest steps")
            print("1. Play normally (all values should be 0/Play).")
            print("2. Touch the finish (see which becomes 1/WIN).")
            print("3. Click Replay (see which returns to 0/Play).")
            
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\nMonitor stopped.")

if __name__ == "__main__":
    main()
    
