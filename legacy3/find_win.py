import pymem
import pymem.process
import time

# Configuration
GAME_PROCESS = "GeometryDash.exe"

# Pointer chain must match env.py.
POINTER_BASE_OFFSET = 0x6A4E68
POINTER_CHAIN_X = [0x130, 0x10, 0x208, 0xD98, 0x130, 0x10, 0xA90]

def get_pointer_addr(pm, base, offsets):
    try:
        addr = pm.read_longlong(base)
        for offset in offsets[:-1]:
            addr = pm.read_longlong(addr + offset)
        return addr + offsets[-1]
    except: return 0

def find_win_offset():
    print(">>> Initializing win pointer scanner...")
    
    try:
        pm = pymem.Pymem(GAME_PROCESS)
        base_address = pymem.process.module_from_name(pm.process_handle, GAME_PROCESS).lpBaseOfDll
        print(f"Connected | base address: {hex(base_address)}")
    except Exception as e:
        print(f"Failed to connect to game: {e}")
        return

    # Resolve X anchor.
    print("\nSearching for X anchor...")
    x_addr = 0
    while x_addr == 0:
        x_addr = get_pointer_addr(pm, base_address + POINTER_BASE_OFFSET, POINTER_CHAIN_X)
        if x_addr == 0:
            print("\r[Waiting] Enter a level...", end="")
            time.sleep(1)
            
    print(f"\nLocked X anchor: {hex(x_addr)}")
    
    # Search range (status flags are usually near coords).
    SEARCH_RANGE = 0x2000 
    start_addr = x_addr - SEARCH_RANGE
    size = SEARCH_RANGE * 2
    
    print("==================================================")
    print("About to take 3 state samples (playing vs win).")
    print("Tip: use a short custom level for quick testing.")
    print("==================================================")

    # --- STEP 1: A1 (playing) ---
    print("\n[Step 1/3]: Enter the level and stay in playing state (do not win or die).")
    input(">>> After confirming [playing], press Enter to record A1...")
    try:
        data_a1 = pm.read_bytes(start_addr, size)
        print("A1 recorded.")
    except: return

    # --- STEP 2: B1 (win) ---
    print("\n[Step 2/3]: Complete the level and stay on the Level Complete screen.")
    input(">>> After confirming [win], press Enter to record B1...")
    try:
        data_b1 = pm.read_bytes(start_addr, size)
        print("B1 recorded.")
    except: return

    # --- STEP 3: A2 (playing) ---
    print("\n[Step 3/3]: Click Replay or exit and re-enter to return to playing state.")
    input(">>> After confirming [playing], press Enter to record A2...")
    try:
        data_a2 = pm.read_bytes(start_addr, size)
        print("A2 recorded.")
    except: return

    # Analysis.
    print("\n>>> Analyzing memory differences...")
    candidates = []
    
    for i in range(size):
        a1 = data_a1[i]
        b1 = data_b1[i]
        a2 = data_a2[i]
        
        # Condition: playing=0, win=1.
        if a1 == 0 and b1 == 1 and a2 == 0:
            offset = i - SEARCH_RANGE
            candidates.append(offset)

    # Output results.
    print(f"\n================ Scan results ({len(candidates)} candidates) ================")
    if len(candidates) == 0:
        print("Not found. Range may be too small, or your win did not trigger a memory change.")
    else:
        print(f"{'Relative offset (OFFSET)':<20} | Note")
        print("-" * 50)
        for off in candidates:
            hex_str = hex(off)
            if off > 0: hex_str = "+" + hex_str
            print(f"{hex_str:<20} | Perfect candidate (Playing=0, Win=1)")
            
        print("-" * 50)
        print("Prefer the offset closest to X (smallest absolute value).")
        print("After finding it, add OFFSET_X_TO_WIN = ... in env.py.")

if __name__ == "__main__":
    find_win_offset()
    
    
    
