import pymem
import pymem.process
import time
import sys

# Configuration
GAME_PROCESS = "GeometryDash.exe"

# Pointer chain must match env.py so offsets are relative to X.
POINTER_BASE_OFFSET = 0x6A4E68
POINTER_CHAIN_X = [0x130, 0x10, 0x208, 0xD98, 0x130, 0x10, 0xA90]

def get_pointer_addr(pm, base, offsets):
    try:
        addr = pm.read_longlong(base)
        for offset in offsets[:-1]:
            addr = pm.read_longlong(addr + offset)
        return addr + offsets[-1]
    except:
        return 0

def find_dead_offset():
    print(">>> Initializing death pointer scanner...")
    
    # Connect to game.
    try:
        pm = pymem.Pymem(GAME_PROCESS)
        base_address = pymem.process.module_from_name(
            pm.process_handle, GAME_PROCESS
        ).lpBaseOfDll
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
            print("\r[Waiting] X not readable; enter a level...", end="")
            time.sleep(1)
            
    print(f"\nLocked X anchor address: {hex(x_addr)}")
    
    # Search range around X; is_dead is usually nearby.
    SEARCH_RANGE = 0x1000 
    start_addr = x_addr - SEARCH_RANGE
    end_addr = x_addr + SEARCH_RANGE
    size = end_addr - start_addr
    
    print(f"[Ready] Scan range: {hex(start_addr)} to {hex(end_addr)}")
    print("==================================================")
    print("About to take 5 state samples (alive vs dead).")
    print("Follow the instructions strictly; avoid extra actions.")
    print("==================================================")

    # --- STEP 1: A1 (alive) ---
    print("\n[Step 1/5]: Reset the level and stay alive (stand still at start).")
    input(">>> After confirming [alive], press Enter to record A1...")
    try:
        data_a1 = pm.read_bytes(start_addr, size)
        print("A1 (alive) recorded.")
    except: return

    # --- STEP 2: B1 (dead) ---
    print("\n[Step 2/5]: Crash the cube and stay on the Restart screen.")
    input(">>> After confirming [dead], press Enter to record B1...")
    try:
        data_b1 = pm.read_bytes(start_addr, size)
        print("B1 (dead) recorded.")
    except: return

    # --- STEP 3: A2 (alive) ---
    print("\n[Step 3/5]: Click Restart to respawn and stay still at start.")
    input(">>> After confirming [alive], press Enter to record A2...")
    try:
        data_a2 = pm.read_bytes(start_addr, size)
        print("A2 (alive) recorded.")
    except: return

    # --- STEP 4: B2 (dead) ---
    print("\n[Step 4/5]: Crash again.")
    input(">>> After confirming [dead], press Enter to record B2...")
    try:
        data_b2 = pm.read_bytes(start_addr, size)
        print("B2 (dead) recorded.")
    except: return

    # --- STEP 5: A3 (alive) ---
    print("\n[Step 5/5]: Respawn one last time.")
    input(">>> After confirming [alive], press Enter to record A3...")
    try:
        data_a3 = pm.read_bytes(start_addr, size)
        print("A3 (alive) recorded.")
    except: return

    # Analysis.
    print("\n>>> Comparing 5 memory snapshots...")
    candidates = []
    
    for i in range(size):
        # Read 5 samples.
        a1 = data_a1[i]
        b1 = data_b1[i]
        a2 = data_a2[i]
        b2 = data_b2[i]
        a3 = data_a3[i]
        
        # Filter: alive values equal, dead values equal, and alive != dead.
        if (a1 == a2 == a3) and (b1 == b2) and (a1 != b1):
            offset_from_x = i - SEARCH_RANGE
            
            # Focus on bool candidates (alive=0, dead=1).
            note = "Unknown type"
            is_target = False
            
            if a1 == 0 and b1 == 1: 
                note = "Perfect target (Alive=0, Dead=1)"
                is_target = True
            elif a1 == 1 and b1 == 0:
                note = "Inverted target (Alive=1, Dead=0)"
            else:
                note = f"Value change ({a1} -> {b1})"

            # Keep only likely targets.
            if is_target:
                candidates.append({
                    "offset": offset_from_x,
                    "note": note
                })

    # Output results.
    print(f"\n================ Scan results ({len(candidates)} candidates) ================")
    
    if len(candidates) == 0:
        print("Not found. Range may be too small, or is_dead is not here.")
        print("Tip: verify the X address, or search manually with Cheat Engine.")
    else:
        print("Found candidate addresses. Put the [OFFSET] below into env.py as OFFSET_X_TO_DEAD.")
        print("-" * 60)
        print(f"{'Relative offset (OFFSET)':<20} | {'Note'}")
        print("-" * 60)
        for c in candidates:
            # Format offset as hex string (e.g., 0x123 or -0x123).
            off = c['offset']
            hex_str = hex(off)
            if off > 0: hex_str = "+" + hex_str
            
            print(f"{hex_str:<20} | {c['note']}")
            
        print("-" * 60)
        print("If there are multiple results, choose the smallest absolute offset (closest to X).")

if __name__ == "__main__":
    find_dead_offset()
    
    
    
