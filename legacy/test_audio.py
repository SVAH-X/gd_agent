# test_terminal_audio.py
import time
from legacy.env import GeometryDashEnv, GDEConfig

def main():
    cfg = GDEConfig()

    # Store outputs under gd_agent/test_runs.
    cfg.terminal_save.base_dir = "test_runs"
    cfg.terminal_save.save_all = True
    cfg.terminal_save.pre_sec = 0.7
    cfg.terminal_save.post_sec = 0.3

    # If you know the loopback index, hardcode it for stability.
    # cfg.audio.device = 14

    env = GeometryDashEnv(cfg)
    env.start()

    print("Started. Open GD, enter a level, die/complete a few times.")
    print(f"Saving to: {env.term_logger.run_dir}")
    print("Press Ctrl+C to stop.\n")

    env.reset()

    try:
        while True:
            # action=0 means no input; script only records and saves.
            _, r, done, info = env.step(0)

            if done:
                term = info.get("terminal")
                dbg = info.get("audio", {})
                print(
                    f"[TERMINAL] {term} | ep={info.get('episode_id')} step={info.get('episode_steps')} "
                    f"cd={dbg.get('corr_death', 0):.3f} cc={dbg.get('corr_complete', 0):.3f} ra={dbg.get('rms_after', 0):.4f}"
                )
                # Give the game time to return to menu/restart.
                time.sleep(0.3)
                env.reset()

            time.sleep(0.02)  # Reduce CPU usage.
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        env.close()

if __name__ == "__main__":
    main()
