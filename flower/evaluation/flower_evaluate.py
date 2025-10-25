from collections import Counter, defaultdict
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any

from omegaconf import OmegaConf

# This is for using the locally installed repo clone when using slurm
sys.path.insert(0, Path(__file__).absolute().parents[2].as_posix())
import hydra
import numpy as np
from pytorch_lightning import seed_everything
from termcolor import colored
from tqdm.auto import tqdm
import wandb
import torch.distributed as dist

from flower.evaluation.multistep_sequences import get_sequences
from flower.evaluation.utils import get_default_mode_and_env, get_env_state_for_initial_condition, join_vis_lang
from flower.rollout.rollout_video import RolloutVideo

logger = logging.getLogger(__name__)
_DEBUG_BREAKPOINT_TRIGGERED = False
EXPECTED_NUM_SAMPLING_STEPS = 4
EXPECTED_MULTISTEP = 10


def _maybe_debug_pause_with_image(obs: Any, cfg) -> None:
    """When debug mode is enabled, save the current observation image and drop into pdb once."""
    global _DEBUG_BREAKPOINT_TRIGGERED
    if not getattr(cfg, "debug", False) or _DEBUG_BREAKPOINT_TRIGGERED:
        return

    _DEBUG_BREAKPOINT_TRIGGERED = True

    save_path = Path.cwd() / "debug_input_image.png"
    try:
        import torch
        from torchvision.utils import save_image
    except ImportError as exc:
        print(f"[debug] Skipping debug image save (missing dependency): {exc}")
    else:
        rgb_static = None
        if isinstance(obs, dict):
            rgb_obs = obs.get("rgb_obs", {})
            if isinstance(rgb_obs, dict):
                rgb_static = rgb_obs.get("rgb_static")
        if rgb_static is None:
            print("[debug] Skipping debug image save (rgb_static not in observation).")
        else:
            tensor = torch.as_tensor(rgb_static).detach()
            if tensor.ndim == 3:
                tensor = tensor.unsqueeze(0)
            tensor = tensor.float().cpu()
            mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
            std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
            unnormalized = tensor * std + mean
            unnormalized = unnormalized.clamp(0.0, 1.0)
            save_image(unnormalized, save_path)
            print(f"[debug] Saved debug observation to {save_path}")

    import pdb  # Lazy import to avoid overhead when debug is disabled
    pdb.set_trace()


def _validate_sampling_hyperparams(cfg) -> None:
    """Ensure evaluation sampling hyperparameters match the trained model defaults."""
    num_steps = getattr(cfg, "num_sampling_steps", None)
    multistep = getattr(cfg, "multistep", None)

    if num_steps not in (None, EXPECTED_NUM_SAMPLING_STEPS):
        raise ValueError(
            f"Evaluation config uses num_sampling_steps={num_steps}, "
            f"but the trained model expects {EXPECTED_NUM_SAMPLING_STEPS}. "
            "Update the config or adjust the expectation if the training setup changed."
        )


def _to_numpy(array_like):
    """Best-effort conversion of tensors or lists to numpy arrays."""
    if array_like is None:
        return None
    try:
        import torch
        if isinstance(array_like, torch.Tensor):
            return array_like.detach().cpu().numpy()
    except ImportError:
        pass
    if hasattr(array_like, "detach") and hasattr(array_like, "cpu"):
        return array_like.detach().cpu().numpy()
    if isinstance(array_like, np.ndarray):
        return array_like
    try:
        return np.asarray(array_like)
    except Exception:
        return None


def _summarize_numeric(array_like):
    """Return shape/min/max/mean summary for numeric arrays."""
    arr = _to_numpy(array_like)
    if arr is None:
        return None
    summary = {
        "shape": list(arr.shape),
        "min": float(arr.min()) if arr.size else None,
        "max": float(arr.max()) if arr.size else None,
        "mean": float(arr.mean()) if arr.size else None,
    }
    return summary


def _log_observation_summary(obs, prefix="obs"):
    if not isinstance(obs, dict):
        logger.info("[io] %s: non-dict observation (%s)", prefix, type(obs))
        return
    rgb_obs = obs.get("rgb_obs", {})
    if isinstance(rgb_obs, dict):
        for cam_name, tensor in rgb_obs.items():
            summary = _summarize_numeric(tensor)
            if summary:
                logger.info("[io] %s.rgb_obs[%s]: %s", prefix, cam_name, summary)
    state_obs = obs.get("state_obs", {})
    if isinstance(state_obs, dict):
        for key, value in state_obs.items():
            summary = _summarize_numeric(value)
            if summary:
                logger.info("[io] %s.state_obs[%s]: %s", prefix, key, summary)
    proprio = obs.get("robot_obs")
    if proprio is not None:
        summary = _summarize_numeric(proprio)
        if summary:
            logger.info("[io] %s.robot_obs: %s", prefix, summary)


def _log_action_summary(step, action):
    summary = _summarize_numeric(action)
    if summary:
        logger.info("[io] step=%d action: %s", step, summary)


def get_video_tag(i):
    if dist.is_available() and dist.is_initialized():
        i = i * dist.get_world_size() + dist.get_rank()
    return f"_long_horizon/sequence_{i}"


def get_log_dir(log_dir):
    if log_dir is not None:
        log_dir = Path(log_dir)
        os.makedirs(log_dir, exist_ok=True)
    else:
        log_dir = Path(__file__).parents[3] / "evaluation"
        if not log_dir.exists():
            log_dir = Path("/tmp/evaluation")

    log_dir = log_dir / "logs" / time.strftime("%Y-%m-%d_%H-%M-%S")
    os.makedirs(log_dir, exist_ok=False)
    print(f"logging to {log_dir}")
    return log_dir


def count_success(results):
    count = Counter(results)
    step_success = []
    for i in range(1, 6):
        n_success = sum(count[j] for j in reversed(range(i, 6)))
        sr = n_success / len(results)
        step_success.append(sr)
    return step_success


def print_and_save(total_results, plan_dicts, cfg, log_dir=None):
    if log_dir is None:
        log_dir = get_log_dir(cfg.train_folder)

    sequences = get_sequences(cfg.num_sequences)

    current_data = {}
    ranking = {}
    for checkpoint, results in total_results.items():
        epoch = checkpoint.stem.split("=")[1]
        print(f"Results for Epoch {epoch}:")
        avg_seq_len = np.mean(results)
        ranking[epoch] = avg_seq_len
        chain_sr = {i + 1: sr for i, sr in enumerate(count_success(results))}
        print(f"Average successful sequence length: {avg_seq_len}")
        print("Success rates for i instructions in a row:")
        for i, sr in chain_sr.items():
            print(f"{i}: {sr * 100:.1f}%")

        cnt_success = Counter()
        cnt_fail = Counter()

        for result, (_, sequence) in zip(results, sequences):
            for successful_tasks in sequence[:result]:
                cnt_success[successful_tasks] += 1
            if result < len(sequence):
                failed_task = sequence[result]
                cnt_fail[failed_task] += 1

        total = cnt_success + cnt_fail
        task_info = {}
        for task in total:
            task_info[task] = {"success": cnt_success[task], "total": total[task]}
            print(f"{task}: {cnt_success[task]} / {total[task]} |  SR: {cnt_success[task] / total[task] * 100:.1f}%")

        data = {"avg_seq_len": avg_seq_len, "chain_sr": chain_sr, "task_info": task_info}
        # Only log to WandB if enabled and initialized
        try:
            if getattr(cfg, "log_wandb", False) and getattr(wandb, "run", None) is not None:
                wandb.log({
                    "avrg_performance/avg_seq_len": avg_seq_len,
                    "avrg_performance/chain_sr": chain_sr,
                    "detailed_metrics/task_info": task_info,
                })
        except Exception as e:
            logger.warning(f"Skipping wandb.log due to: {e}")
        current_data[epoch] = data

        print()
    previous_data = {}
    try:
        with open(log_dir / "results.json", "r") as file:
            previous_data = json.load(file)
    except FileNotFoundError:
        pass
    json_data = {**previous_data, **current_data}
    with open(log_dir / "results.json", "w") as file:
        json.dump(json_data, file, indent=2)
    print(f"Best model: epoch {max(ranking, key=ranking.get)} with average sequences length of {max(ranking.values())}")


def evaluate_policy(model, env, lang_embeddings, cfg, num_videos=0, save_dir=None):
    task_oracle = hydra.utils.instantiate(cfg.tasks)
    val_annotations = cfg.annotations

    # video stuff
    if num_videos > 0:
        rollout_video = RolloutVideo(
            logger=logger,
            empty_cache=False,
            log_to_file=True,
            save_dir=save_dir,
            resolution_scale=1,
        )
    else:
        rollout_video = None

    eval_sequences = get_sequences(cfg.num_sequences)

    results = []
    plans = defaultdict(list)

    if not cfg.debug:
        eval_sequences = tqdm(eval_sequences, position=0, leave=True)

    for i, (initial_state, eval_sequence) in enumerate(eval_sequences):
        record = i < num_videos
        result = evaluate_sequence(
            env, model, task_oracle, initial_state, eval_sequence, lang_embeddings, val_annotations, cfg, record, rollout_video, i
        )
        results.append(result)
        if record:
            rollout_video.write_to_tmp()
        if not cfg.debug:
            success_rates = count_success(results)
            average_rate = sum(success_rates) / len(success_rates) * 5
            description = " ".join([f"{i + 1}/5 : {v * 100:.1f}% |" for i, v in enumerate(success_rates)])
            description += f" Average: {average_rate:.1f} |"
            eval_sequences.set_description(description)

    if num_videos > 0:
        # log rollout videos
        rollout_video._log_videos_to_file(0, save_as_video=False)
    return results, plans


def evaluate_sequence(
    env, model, task_checker, initial_state, eval_sequence, lang_embeddings, val_annotations, cfg, record, rollout_video, i
):
    robot_obs, scene_obs = get_env_state_for_initial_condition(initial_state)
    env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
    if record:
        caption = " | ".join(eval_sequence)
        rollout_video.new_video(tag=get_video_tag(i), caption=caption)
    success_counter = 0
    if cfg.debug:
        time.sleep(1)
        print()
        print()
        print(f"Evaluating sequence: {' -> '.join(eval_sequence)}")
        print("Subtask: ", end="")
    for subtask in eval_sequence:
        if record:
            rollout_video.new_subtask()
        success = rollout(env, model, task_checker, cfg, subtask, lang_embeddings, val_annotations, record, rollout_video)
        if record:
            rollout_video.draw_outcome(success)
        if success:
            success_counter += 1
        else:
            return success_counter
    return success_counter


def rollout(env, model, task_oracle, cfg, subtask, lang_embeddings, val_annotations, record=False, rollout_video=None):
    if cfg.debug:
        print(f"{subtask} ", end="")
        time.sleep(0.5)
    obs = env.get_obs()
    _maybe_debug_pause_with_image(obs, cfg)
    # get lang annotation for subtask
    lang_annotation = val_annotations[subtask][0]
    # get language goal embedding
    # goal = lang_embeddings.get_lang_goal(lang_annotation)
    goal = {}
    goal['lang_text'] = val_annotations[subtask][0]
    if cfg.log_io:
        goal_text = goal.get("lang_text") if isinstance(goal, dict) else goal
        logger.info("[io] Starting rollout for subtask='%s' goal='%s'", subtask, goal_text)
        _log_observation_summary(obs, prefix="obs_init")
    model.reset()
    start_info = env.get_info()

    for step in range(cfg.ep_len):
        action = model.step(obs, goal)
        if cfg.log_io:
            _log_action_summary(step, action)
        obs, _, _, current_info = env.step(action)
        if cfg.log_io:
            _log_observation_summary(obs, prefix=f"obs_step{step+1}")
        if cfg.debug:
            img = env.render(mode="rgb_array")
            join_vis_lang(img, lang_annotation)
            # time.sleep(0.1)
        if record:
            # update video
            rollout_video.update(obs["rgb_obs"]["rgb_static"])
        # check if current step solves a task
        current_task_info = task_oracle.get_task_info_for_set(start_info, current_info, {subtask})
        if len(current_task_info) > 0:
            if cfg.debug:
                print(colored("success", "green"), end=" ")
            if record:
                rollout_video.add_language_instruction(lang_annotation)
            return True
    if cfg.debug:
        print(colored("fail", "red"), end=" ")
    if record:
        rollout_video.add_language_instruction(lang_annotation)
    return False


@hydra.main(config_path="../../conf", config_name="eval_calvin_working", version_base=None)
def main(cfg):
    log_wandb = cfg.log_wandb
    _validate_sampling_hyperparams(cfg)
    logger.setLevel(logging.INFO if cfg.log_io else logging.getLogger().level)
    # torch.cuda.set_device(cfg.device)
    seed_everything(0, workers=True) 
    lang_embeddings = None
    env = None
    results = {}
    plans = {}

    print(cfg.device)
    model, env, _, lang_embeddings = get_default_mode_and_env(
        cfg.train_folder,
        cfg.dataset_path,
        cfg.checkpoint,
        env=env,
        lang_embeddings=lang_embeddings,
        eval_cfg_overwrite=cfg.eval_cfg_overwrite,
        device_id=cfg.device,
    )

    model = model.to(cfg.device)

    if cfg.num_sampling_steps is not None:
        model.num_sampling_steps = cfg.num_sampling_steps
    if cfg.multistep is not None:
        model.multistep = cfg.multistep
    print(model.num_sampling_steps, model.multistep)

    # Using relative actions with CALVIN format (no action bounds needed)
    print("Using CALVIN relative action format with proper scaling")

    model.eval()

    # Force use of configured log_dir instead of Hydra's automatic output directory
    log_dir = Path(cfg.log_dir)
    os.makedirs(log_dir, exist_ok=True)
    log_dir = log_dir / "logs" / time.strftime("%Y-%m-%d_%H-%M-%S")
    os.makedirs(log_dir, exist_ok=False)
    print(f"logging to {log_dir}")
    if log_wandb:
        os.makedirs(log_dir / "wandb", exist_ok=False)
        run = wandb.init(
            project='mode_calvin_eval',
            entity=cfg.wandb_entity,
            # group=cfg.model_name + cfg.sampler_type + '_' + str(cfg.num_sampling_steps) + '_steps_' + str(cfg.num_sequences) + '_rollouts_',
            config=OmegaConf.to_object(cfg),
            # dir=log_dir / "wandb",
        )

    results[Path(cfg.checkpoint)], plans[Path(cfg.checkpoint)] = evaluate_policy(model, env, lang_embeddings, cfg, num_videos=cfg.num_videos, save_dir=Path(log_dir))
    print_and_save(results, plans, cfg, log_dir=log_dir)
    
    if log_wandb:
        run.finish()


if __name__ == "__main__":
    os.environ["PL_TORCH_DISTRIBUTED_BACKEND"] = "gloo"
    # Set CUDA device IDs
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    main()
