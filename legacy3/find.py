from legacy3.env_mem import GeometryDashMemoryEnv
import time

def scan_input_ababa():
    print(">>> Initializing environment...")
    env = GeometryDashMemoryEnv()
    
    # Resolve X anchor address.
    base_offset = 0x6A4E68
    pointer_chain = [0x130, 0x10, 0x208, 0xD98, 0x130, 0x10, 0xA90]
    
    x_addr = 0
    while x_addr == 0:
        if env.pm:
            x_addr = env.get_pointer_addr(env.base_address + base_offset, pointer_chain)
        if x_addr == 0:
            print("\r[Waiting] Enter the game (try placing a block in Level Editor for testing)...", end="")
            time.sleep(1)
            
    print(f"\n[Locked] X anchor address: {hex(x_addr)}")
    
    # Search range around X (±8KB).
    SEARCH_RANGE = 0x2000 
    start_addr = x_addr - SEARCH_RANGE
    end_addr = x_addr + SEARCH_RANGE
    size = end_addr - start_addr
    
    print(f"[Ready] Deep scan range: {hex(start_addr)} to {hex(end_addr)}")
    print("==================================================")
    print("Will perform 5-step validation (ABABA test). Follow instructions strictly.")
    print("==================================================")
    
    # --- STEP 1: A1 (release) ---
    print("\n[Step 1/5]: Release all keys and stay still.")
    input(">>> When ready, press Enter to record [A1]...")
    try:
        data_a1 = env.pm.read_bytes(start_addr, size)
        print("A1 recorded.")
    except: return

    # --- STEP 2: B1 (hold) ---
    print("\n[Step 2/5]: Hold the left mouse button.")
    input(">>> Keep holding and press Enter to record [B1]...")
    try:
        data_b1 = env.pm.read_bytes(start_addr, size)
        print("B1 recorded.")
    except: return

    # --- STEP 3: A2 (release) ---
    print("\n[Step 3/5]: Release the button.")
    input(">>> After release, press Enter to record [A2]...")
    try:
        data_a2 = env.pm.read_bytes(start_addr, size)
        print("A2 recorded.")
    except: return

    # --- STEP 4: B2 (hold) ---
    print("\n[Step 4/5]: Hold the left mouse button again.")
    input(">>> Keep holding and press Enter to record [B2]...")
    try:
        data_b2 = env.pm.read_bytes(start_addr, size)
        print("B2 recorded.")
    except: return

    # --- STEP 5: A3 (release) ---
    print("\n[Step 5/5]: Release one last time.")
    input(">>> After release, press Enter to record [A3]...")
    try:
        data_a3 = env.pm.read_bytes(start_addr, size)
        print("A3 recorded.")
    except: return

    # ABABA filter analysis.
    print("\n>>> Running deep compare (strict mode)...")
    candidates = []
    
    for i in range(size):
        # Read this byte across the five samples.
        a1 = data_a1[i]
        b1 = data_b1[i]
        a2 = data_a2[i]
        b2 = data_b2[i]
        a3 = data_a3[i]
        
        # Filter: A samples equal, B samples equal, and A != B.
        
        if (a1 == a2 == a3) and (b1 == b2) and (a1 != b1):
            offset = i - SEARCH_RANGE
            
            # Classify candidate.
            note = "Unknown"
            if a1 == 0 and b1 == 1: note = "Standard bool (0->1)"
            elif a1 == 1 and b1 == 0: note = "Inverted bool (1->0)"
            elif a1 == 0 and b1 > 0: note = f"Value (0->{b1})"
            
            candidates.append({
                "offset": offset,
                "addr": start_addr + i,
                "val_rel": a1,
                "val_hold": b1,
                "note": note
            })

    # Output results.
    print(f"\n================ Survivor list ({len(candidates)} candidates) ================")
    if len(candidates) == 0:
        print("No addresses passed. Range may be too small or the input variable is elsewhere.")
    else:
        print(f"{'Offset':<15} | {'Release':<6} | {'Hold':<6} | {'Note'}")
        print("-" * 60)
        for c in candidates:
            # Format offset.
            off = c['offset']
            hex_off = hex(off)
            if off > 0: hex_off = "+" + hex_off
            
            print(f"{hex_off:<15} | {c['val_rel']:<6} | {c['val_hold']:<6} | {c['note']}")

    print("\nNext steps")
    print("Note offsets with stronger signals and put them into check_dual.py for final verification.")
    print("Focus on smaller offsets (within +/- 0x500).")

if __name__ == "__main__":
    scan_input_ababa()
    
    
    
