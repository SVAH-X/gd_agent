# /mnt/d/gd_agent/train_dreamer.py
import warnings
import dreamerv3
import embodied
from wsl_proxy_env import RemoteGeometryDashEnv
import numpy as np
import os
import glob

warnings.filterwarnings('ignore', ".*truncated to dtype int32.*")

# Configuration: output folder from reconstruct.py.
DEMO_DIR = "dataset_v1_final"

def inject_demonstrations(replay):
    """
    Inject IDM-verified expert data into the Dreamer replay buffer.
    """
    if not os.path.exists(DEMO_DIR):
        print(f"Warning: expert data directory {DEMO_DIR} not found; training from scratch.")
        return

    files = sorted(glob.glob(os.path.join(DEMO_DIR, "*.npz")))
    if not files:
        print(f"Warning: no .npz files found in {DEMO_DIR}; training from scratch.")
        return

    print(f"Injecting expert memory (behavior cloning)... Found {len(files)} demo files.")
    
    total_steps = 0
    injected_eps = 0

    for f_path in files:
        try:
            with np.load(f_path) as data:
                images = data['images']
                actions = data['actions']
                states = data['states']
            
            length = len(images)
            if length < 10:
                continue

            # Initialize episode buffers.
            episode = {
                'image': [], 'action': [], 'reward': [],
                'is_first': [], 'is_last': [], 'is_terminal': [], 'is_win': []
            }

            prev_x = states[0, 0]

            for i in range(length):
                episode['image'].append(images[i])
                
                # Action conversion: int -> one-hot vector.
                act_idx = int(actions[i])
                act_vec = np.zeros(2, dtype=np.float32)
                if act_idx == 1:
                    act_vec[1] = 1.0  # Press
                else:
                    act_vec[0] = 1.0  # Release
                episode['action'].append(act_vec)

                # Reward calculation (matches env).
                curr_x = states[i, 0]
                delta_x = curr_x - prev_x
                reward = 0.01
                if delta_x > 0 and delta_x < 100:
                    reward += delta_x * 0.1
                
                is_last = (i == length - 1)
                if is_last:
                    reward = -100.0
                
                episode['reward'].append(np.float32(reward))
                prev_x = curr_x

                episode['is_first'].append(i == 0)
                episode['is_last'].append(is_last)
                episode['is_terminal'].append(is_last)
                episode['is_win'].append(False)

            # Insert into replay buffer.
            ep_data = {k: np.array(v) for k, v in episode.items()}
            for i in range(length):
                tran = {k: v[i] for k, v in ep_data.items()}
                replay.add(tran)
            
            total_steps += length
            injected_eps += 1

        except Exception as e:
            print(f"Failed to read {f_path}: {e}")

    print(f"Memory injection complete. Dreamer now has {injected_eps} episodes of experience ({total_steps} steps).")

def main():
    # Configuration.
    defaults = dreamerv3.configs['defaults']
    update_params = {
        'logdir': 'logdir/run_stereo_madness_v1',
        'run.train_ratio': 32,
        'run.log_every': 60,
        'run.save_every': 900,  # Save every 15 minutes as a fallback.
        'batch_size': 16,
        'batch_length': 64,
        'jax.policy_devices': [0],
        'jax.train_devices': [0],
        'encoder.mlp_keys': '$^', 
        'decoder.mlp_keys': '$^',
        'encoder.cnn_keys': 'image',
        'decoder.cnn_keys': 'image',
    }
    config = embodied.Config(defaults)
    config = config.update(update_params)

    # Logging setup.
    logdir = embodied.Path(config.logdir)
    step = embodied.Counter()
    logger = embodied.Logger(step, [
        embodied.logger.TerminalOutput(),
        embodied.logger.JSONLOutput(logdir, 'metrics.jsonl'),
        embodied.logger.TensorBoardOutput(logdir),
    ])

    # Initialize agent.
    print("Initializing DreamerV3 engine (stable)...")
    
    # Probe environment.
    print("Probing environment spaces...")
    temp_env = RemoteGeometryDashEnv()
    agent = dreamerv3.Agent(temp_env.obs_space, temp_env.act_space, step, config)
    temp_env.close()
    print("Agent ready.")

    # Prepare checkpoint.
    checkpoint = embodied.Checkpoint(logdir / 'checkpoint.ckpt')
    checkpoint.step = step
    checkpoint.agent = agent

    # Create training environment.
    print("Establishing training connection...")
    real_env = RemoteGeometryDashEnv()
    train_env = embodied.BatchEnv([real_env], parallel=False)
    
    # Create replay buffer.
    replay = embodied.replay.Uniform(
        config.batch_size, config.replay_size, logdir / 'replay')

    # Inject expert demonstrations.
    inject_demonstrations(replay)
    
    # Load checkpoint.
    checkpoint.replay = replay
    checkpoint.load_or_save()

    # Training loop.
    print("Starting training loop (auto-save on win enabled)...")
    
    driver = embodied.Driver(train_env)
    
    # Policy function.
    def policy(*args):
        return agent.policy(*args, mode='explore' if step < config.run.expl_until else 'train')

    # Callback: detect wins.
    def on_step(tran, worker):
        step.increment()
        
        # Win detection.
        if tran['is_win'].any():
            print("\n" + "="*40)
            print("Win signal detected. Saving model now.")
            print("="*40 + "\n")
            checkpoint.save()

    driver.on_step(on_step)
    driver.on_step(replay.add)

    # Constants.
    PREFILL_STEPS = 1024  # Prefill steps.
    TRAIN_STEPS = 1       # Training steps per collection.

    # Dataset iterator cache.
    dataset_iter = None

    # Main loop.
    while step < config.run.steps:
        # Collect 100 steps.
        driver(policy, steps=100)
        
        # Train agent.
        if step > PREFILL_STEPS:
            for _ in range(TRAIN_STEPS):
                try:
                    if dataset_iter is None:
                        dataset_iter = iter(replay.dataset(config.batch_size, config.batch_length))
                    
                    data = next(dataset_iter)
                    outs, state, mets = agent.train(data)
                    logger.add(mets)
                except (StopIteration, Exception) as e:
                    print(f"Training warning: {e} (retrying...)")
                    dataset_iter = None  # Reset iterator.

        # Periodic checkpoint.
        # Cast Counter to int for modulo.
        if int(step) % config.run.save_every == 0:
            checkpoint.save()

        # Log metrics.
        # Cast Counter to int for modulo.
        if int(step) % config.run.log_every == 0:
            logger.write()

if __name__ == '__main__':
    main()
    
    
    
