"""
Tutorial: Training an RL angular controller with a digital twin.

This script demonstrates the Deep Loop Shaping workflow:
1. digital-twin ASC environment,
2. inspect observations and actions,
3. train a policy briefly,
4. evaluate it against a classical baseline,
5. save simple ASD diagnostics.
"""

# ----------------------------
# Imports
# ----------------------------
import os
import signal
import sys

import matplotlib
matplotlib.use("Agg")

def hard_exit(signum, frame):
    print("\n[INFO] Interrupt received. Hard-exiting tutorial script.")
    sys.stdout.flush()
    os._exit(130)

signal.signal(signal.SIGINT, hard_exit)
signal.signal(signal.SIGTERM, hard_exit)

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import tensorflow as tf
import sonnet as snt

from acme import environment_loop
from acme import specs
from acme.agents.tf import dmpo
from acme.tf import losses
from acme.tf import networks
from acme.tf import utils as tf2_utils
from acme.utils import loggers

from custom_networks.squidward import SquidwardCriticNetwork
from SimulationASC.rl_environment.environment import env_constructors
from SimulationASC.rl_environment.environment import env_wrappers
from SimulationASC.rl_environment.environment import reward_wrappers


# ----------------------------
# Tutorial configuration
# ----------------------------
DEMO_MODE = True
USE_SPONGEBOB = True
USE_RESIDUAL_ACTIONS = False   # ← Exercise 2: set True to add classical ctrl on top of RL
ACTION_SCALE = 1e-8            # ← Exercise 1: try 1e-9 (too small) or 1e-5 (too large)

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "results/tutorial_run")
os.makedirs(OUTPUT_DIR, exist_ok=True)
BASELINE_FILE = "baseline_pitch_timeseries.csv"

N_EPISODES = 1 if DEMO_MODE else 30

T_FFT = 2 if DEMO_MODE else 64
T_BATCH = 8 if DEMO_MODE else 1024
T_EVAL  = 8 if DEMO_MODE else 1024
MAX_EVAL_STEPS = 30_000 if DEMO_MODE else None

FS = 256

# ----------------------------
# Compatibility fix
# ----------------------------
if not hasattr(np, "int"):
    np.int = int


# ----------------------------
# Utility functions
# ----------------------------
def flatten_and_cast(x):
    """Flatten nested observations into one float32 tensor."""
    return tf.concat(
        [
            tf.reshape(tf.cast(t, tf.float32), [tf.shape(t)[0], -1])
            for t in tf.nest.flatten(x)
        ],
        axis=-1,
    )


def compute_ASD(timeseries, t_fft=T_FFT, fs=FS):
    """Return frequency, ASD, and RMS estimate."""
    n_fft = t_fft * fs
    window = signal.kaiser(n_fft, beta=35)
    ff, ASD = signal.welch(
        timeseries,
        fs=fs,
        window=window,
        nperseg=n_fft,
        noverlap=n_fft // 2,
    )
    rms = np.sqrt(1.0 / t_fft * np.sum(ASD))
    return ff, ASD, rms


def get_episode_record(wrapped_env):
    """Access the internal simulation record from wrapped Acme/dm_env wrappers."""
    return wrapped_env._environment._environment.episode_record


# ----------------------------
# Load classical baseline
# ----------------------------
baseline = np.genfromtxt(BASELINE_FILE, delimiter=" ")
ts_baseline_itm = baseline[:, 0]
ts_baseline_etm = baseline[:, 1]


# ----------------------------
# Select policy architecture
# ----------------------------
if USE_SPONGEBOB:
    from custom_networks.spongebob import SpongebobPolicyNetwork

    PolicyClass = SpongebobPolicyNetwork
    N_FRAMES_TO_STACK = 128
    POLICY_NAME = "Spongebob"
else:
    from custom_networks.squidward import SquidwardPolicyNetwork

    PolicyClass = SquidwardPolicyNetwork
    N_FRAMES_TO_STACK = 256
    POLICY_NAME = "Squidward"


print(f"[INFO] Demo mode: {DEMO_MODE}")
print(f"[INFO] Policy architecture: {POLICY_NAME}")
print(f"[INFO] Episode length: {T_BATCH} s ({T_BATCH * FS} steps)")
print(f"[INFO] Output directory: {OUTPUT_DIR}")


# ----------------------------
# Build training environment
# ----------------------------

environment = env_constructors.make_environment(
    evaluation=False,
    action_scale=ACTION_SCALE,
    residual_actions=USE_RESIDUAL_ACTIONS,
    t_batch=T_BATCH,
    t_batch_eval=T_EVAL,
    n_frames_to_stack=N_FRAMES_TO_STACK,
)

environment_spec = specs.make_environment_spec(environment)

print("\n[INFO] Observation specification:")
for key, value in environment_spec.observations.items():
    print(f"  {key}: shape={value.shape}, dtype={value.dtype}")

print("\n[INFO] Action specification:")
print(environment_spec.actions)

print("\n[INFO] Key signals used in this tutorial:")
print("  readout_t          -> sensed angular error; this is the main controller input")
print("  control_t          -> previous control action")
print("  filtered_control_t -> filtered actuation signal; useful for control-effort penalties")
print("  tstP_t             -> true ITM/ETM pitch motion; used for diagnostics, not as policy input")
print("  action             -> normalized control command in [-1, 1], later scaled to physical actuation")

# ----------------------------
# Build agent
# ----------------------------
num_dimensions = np.prod(environment_spec.actions.shape, dtype=int)

policy_network = PolicyClass(num_dimensions)

critic_network = SquidwardCriticNetwork(
    action_spec=environment_spec.actions,
    vmin=-150.0,
    vmax=150.0,
    num_atoms=51,
)

observation_network = snt.Sequential([lambda x: flatten_and_cast(x)])
observation_network = snt.allow_empty_variables(observation_network)

dummy_obs = tf2_utils.add_batch_dim(tf2_utils.zeros_like(environment_spec.observations))
_ = observation_network(dummy_obs)

agent_logger = loggers.TerminalLogger(
    label="learner",
    time_delta=5.0 if DEMO_MODE else 30.0,
    print_fn=print,
)

env_loop_logger = loggers.TerminalLogger(
    label="actor",
    time_delta=5.0 if DEMO_MODE else 30.0,
    print_fn=print,
)

policy_loss_module = losses.MPO(
    epsilon=0.1,
    epsilon_penalty=0.005,
    epsilon_mean=0.1,
    epsilon_stddev=1e-7,
    init_log_temperature=10.0,
    init_log_alpha_mean=10.0,
    init_log_alpha_stddev=1000.0,
    action_penalization=False,
    per_dim_constraining=False,
)

agent = dmpo.DistributionalMPO(
    environment_spec=environment_spec,
    policy_network=policy_network,
    critic_network=critic_network,
    observation_network=observation_network,
    target_policy_update_period=2,
    policy_loss_module=policy_loss_module,
    logger=agent_logger,
)

env_loop = environment_loop.EnvironmentLoop(
    environment,
    agent,
    logger=env_loop_logger,
)


# ----------------------------
# Train briefly
# ----------------------------
print("\n[INFO] During training, useful quantities to monitor:")
print("  Critic Loss  -> quality of value/reward prediction")
print("  Policy Loss  -> policy optimization signal")
print("  Pi Stddev    -> exploration scale of the stochastic policy")
print("  Q Max/Min    -> learned value range")

print(f"\n[INFO] Starting training for {N_EPISODES} short tutorial episode(s).")
print("[INFO] Logger frequency increased for tutorial visibility.")

env_loop.run(num_episodes=N_EPISODES)

print("[INFO] Training stage finished.")


# ----------------------------
# Build evaluation environment
# ----------------------------
# For the public tutorial, use a simple educational reward.
# In real detector studies this is extended with frequency-dependent penalties.
reward = reward_wrappers.TutorialReward(
    output_dir=OUTPUT_DIR,
    save_every=100,
)

eval_env = env_constructors.make_environment(
    evaluation=True,
    residual_actions=USE_RESIDUAL_ACTIONS,
    action_scale=ACTION_SCALE,
    t_batch=T_BATCH,
    t_batch_eval=T_EVAL,
    attenuation=None,
    pass_band_edge=10.0,
    n_frames_to_stack=N_FRAMES_TO_STACK,
    reward=reward,
)


# ----------------------------
# Evaluation
# ----------------------------
print("\n[INFO] Running evaluation episode.")

episode_return = 0.0
step_count = 0
timestep = eval_env.reset()

batched_obs = tf2_utils.add_batch_dim(timestep.observation)
print(
    "[INFO] Observation tensor shapes:",
    [tf.shape(x) for x in tf.nest.flatten(batched_obs)],
)

action_sample = []
action_head = []

mean_sampling_network = snt.Sequential(
    [
        policy_network,
        networks.StochasticMeanHead(),
    ]
)

while not timestep.last():
    step_count += 1

    if MAX_EVAL_STEPS is not None and step_count > MAX_EVAL_STEPS:
        print("[INFO] Reached tutorial max evaluation steps.")
        break

    if step_count % 10_000 == 0:
        print(f"[INFO] Evaluation step: {step_count}")

    action = agent.select_action(timestep.observation)
    action = np.asarray(action)

    if action.ndim > 1:
        action = action[0]

    timestep = eval_env.step(action)

    flattened_obs = flatten_and_cast(tf2_utils.add_batch_dim(timestep.observation))
    action_mean = mean_sampling_network(flattened_obs)

    if timestep.reward is not None:
        episode_return += timestep.reward

    action_sample.append(ACTION_SCALE * action)
    action_head.append(ACTION_SCALE * np.asarray(action_mean[0][:]))

print("[INFO] Evaluation complete.")
print(f"[INFO] Evaluation return: {episode_return:.4f}")

if len(action_sample) > 0:
    print(f"[INFO] Final control action: {action_sample[-1]}")

if len(action_sample) > 0:
    normalized_actions = np.asarray(action_sample) / ACTION_SCALE
    saturation_fraction = np.mean(np.abs(normalized_actions) > 0.95)
    action_rms = np.sqrt(np.mean(np.asarray(action_sample) ** 2, axis=0))

    print(f"[INFO] Action saturation fraction: {saturation_fraction:.3f}")
    print(f"[INFO] Physical action RMS per channel: {action_rms}")

np.savetxt(
    os.path.join(OUTPUT_DIR, "sampled_action_timeseries.csv"),
    action_sample,
    delimiter=" ",
)

np.savetxt(
    os.path.join(OUTPUT_DIR, "mean_action_timeseries.csv"),
    action_head,
    delimiter=" ",
)

if len(action_sample) > 0:
    action_array = np.asarray(action_sample)

    plt.figure()
    plt.plot(action_array[:, 0], label="ITM action")
    plt.plot(action_array[:, 1], label="ETM action")
    plt.xlabel("Evaluation step")
    plt.ylabel("Physical control action")
    plt.title("RL control action during evaluation")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    action_plot_file = os.path.join(OUTPUT_DIR, "tutorial_action_timeseries.png")
    plt.savefig(action_plot_file, dpi=300)
    plt.close()

    print(f"[INFO] Saved action diagnostic plot to: {action_plot_file}")

# ----------------------------
# ASD comparison
# ----------------------------
record = get_episode_record(eval_env)

ts_agent_itm = record.tstP_t[:, 0]
ts_agent_etm = record.tstP_t[:, 1]

print(f"[INFO] Recorded evaluation steps: {ts_agent_itm.shape[0]}")

ff, ASD_agent_itm, rms_agent_itm = compute_ASD(ts_agent_itm)
_, ASD_agent_etm, rms_agent_etm = compute_ASD(ts_agent_etm)

_, ASD_baseline_itm, rms_baseline_itm = compute_ASD(ts_baseline_itm)
_, ASD_baseline_etm, rms_baseline_etm = compute_ASD(ts_baseline_etm)

np.savetxt(
    os.path.join(OUTPUT_DIR, "rl_pitch_asd_itm.csv"),
    np.column_stack([ff, np.sqrt(ASD_agent_itm)]),
    delimiter=" ",
)

np.savetxt(
    os.path.join(OUTPUT_DIR, "rl_pitch_asd_etm.csv"),
    np.column_stack([ff, np.sqrt(ASD_agent_etm)]),
    delimiter=" ",
)

plt.figure()
plt.loglog(
    ff,
    np.sqrt(ASD_baseline_itm),
    label=f"classical ITM, RMS={rms_baseline_itm:.2e}",
)
plt.loglog(
    ff,
    np.sqrt(ASD_baseline_etm),
    label=f"classical ETM, RMS={rms_baseline_etm:.2e}",
)
plt.loglog(
    ff,
    np.sqrt(ASD_agent_itm),
    label=f"RL ITM, RMS={rms_agent_itm:.2e}",
)
plt.loglog(
    ff,
    np.sqrt(ASD_agent_etm),
    label=f"RL ETM, RMS={rms_agent_etm:.2e}",
)

plt.xlabel("Frequency [Hz]")
plt.xlim(0.05, 100)
plt.ylabel("Pitch ASD [rad/$\\sqrt{\\mathrm{Hz}}$]")
plt.legend()
plt.grid(True, which="both")
plt.tight_layout()

plot_file = os.path.join(OUTPUT_DIR, "tutorial_ASD_comparison.png")
plt.savefig(plot_file, dpi=300)
plt.close()

print(f"[INFO] Saved ASD comparison to: {plot_file}")

# Force final save so the full evaluation reward history is written
if hasattr(reward, "_save"):
    reward._save()

# ----------------------------
# Reward diagnostics
# ----------------------------
reward_error_file = os.path.join(OUTPUT_DIR, "tutorial_reward_error.csv")
reward_control_file = os.path.join(OUTPUT_DIR, "tutorial_reward_control.csv")
reward_total_file = os.path.join(OUTPUT_DIR, "tutorial_reward_total.csv")

if os.path.exists(reward_error_file):
    reward_error = np.loadtxt(reward_error_file)

    plt.figure()
    plt.plot(reward_error, label="error reward")

    if os.path.exists(reward_control_file):
        reward_control = np.loadtxt(reward_control_file)
        plt.plot(reward_control, label="control reward")

    if os.path.exists(reward_total_file):
        reward_total = np.loadtxt(reward_total_file)
        plt.plot(reward_total, label="total reward", linestyle="--")

    plt.xlabel("Reward step")
    plt.ylabel("Reward")
    plt.title("Tutorial reward diagnostics")
    plt.legend()
    plt.grid()
    plt.tight_layout()

    reward_plot_file = os.path.join(OUTPUT_DIR, "tutorial_reward_diagnostics.png")
    plt.savefig(reward_plot_file, dpi=300)
    plt.close()

    print(f"[INFO] Saved reward diagnostics to: {reward_plot_file}")
else:
    print("[INFO] Reward diagnostic files were not found; skipping reward plot.")