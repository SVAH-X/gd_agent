"""test_env.py

Quick sanity test for env.py.

- Waits for F8 before starting (so you can open/enter the level first)
- Steps with action=0 (no jump)
- Prints terminal events (death/complete) and detector debug

Usage:
  python test_env.py
"""

from env_mod import GeometryDashEnv, GDEConfig

def main():
    env = GeometryDashEnv(GDEConfig())
    env.start()
    obs = env.reset()
    print("obs", obs.shape)

    for step_idx in range(20000):
        obs, r, done, info = env.step(0)
        if done:
            print(
                f"DONE {info.get('terminal')} progress={info.get('progress')} reason={info.get('reason')}"
            )
            obs = env.reset()

        # lightweight periodic print (optional)
        dbg = info.get("progress_debug", {}) or {}
        if step_idx % 25 == 0:
            print(
                f"step={step_idx} paused={info.get('paused', False)} "
                f"progress={info.get('progress')} clean={dbg.get('clean_str')} reason={dbg.get('reason')} "
                f"complete_match={dbg.get('complete_match')} text_diff={dbg.get('text_diff')} n_blobs={dbg.get('n_blobs')}"
            )


    env.close()


if __name__ == "__main__":
    main()
