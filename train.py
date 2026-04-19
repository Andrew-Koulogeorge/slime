import logging
import time

import wandb
import ray

from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args
from slime.utils import logging_utils
from slime.utils.logging_utils import configure_logger, finish_tracking, init_tracking
from slime.utils.misc import should_run_periodic_action
from slime.utils.timer import Timer, timer

logger = logging.getLogger(__name__)
perf_logger = logging.getLogger("slime.perf")


def train(args):
    configure_logger()
    # allocate the GPUs
    pgs = create_placement_groups(args)
    init_tracking(args)

    # create the rollout manager, with sglang engines inside.
    # need to initialize rollout manager first to calculate num_rollout
    rollout_manager, num_rollout_per_epoch = create_rollout_manager(args, pgs["rollout"])

    # create the actor and critic models
    actor_model, critic_model = create_training_models(args, pgs, rollout_manager)

    if args.offload_rollout:
        ray.get(rollout_manager.onload_weights.remote())

    # always update weight first so that sglang has the loaded weights from training.
    if not args.critic_train_only:
        actor_model.update_weights()

        if args.check_weight_update_equal:
            ray.get(rollout_manager.check_weights.remote(action="compare"))

    if args.offload_rollout:
        ray.get(rollout_manager.onload_kv.remote())

    # special case for eval-only
    if args.num_rollout == 0 and args.eval_interval is not None:
        ray.get(rollout_manager.eval.remote(rollout_id=0))

    def offload_train(rollout_id):
        if args.offload_train:
            if args.use_critic:
                critic_model.offload()
                if rollout_id >= args.num_critic_only_steps and not args.critic_train_only:
                    actor_model.offload()
            else:
                actor_model.offload()
        else:
            if args.critic_train_only:
                critic_model.clear_memory()
            else:
                actor_model.clear_memory()

    def save(rollout_id):
        if (not args.use_critic) or (rollout_id >= args.num_critic_only_steps and not args.critic_train_only):
            actor_model.save_model(
                rollout_id,
                force_sync=rollout_id == args.num_rollout - 1,
            )
        if args.use_critic:
            critic_model.save_model(
                rollout_id,
                force_sync=rollout_id == args.num_rollout - 1,
            )
        if args.rollout_global_dataset:
            ray.get(rollout_manager.save.remote(rollout_id))

    # train loop.
    # note that for async training, one can change the position of the sync operation(ray.get).
    Timer().start("train_loop")
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        if args.eval_interval is not None and rollout_id == 0 and not args.skip_eval_before_train:
            ray.get(rollout_manager.eval.remote(rollout_id))

        with timer("rollout"):
            rollout_data_ref, rollout_log = ray.get(rollout_manager.generate.remote(rollout_id))

        logger.info(f"[SLIME DEBUG] driver got rollout_log type={type(rollout_log).__name__} wandb.run={'active' if wandb.run is not None else 'None'}")

        if args.offload_rollout:
            ray.get(rollout_manager.offload.remote())

        with timer("sync_train"):
            if args.use_critic:
                critic_train_handle = critic_model.async_train(rollout_id, rollout_data_ref)
                if rollout_id >= args.num_critic_only_steps and not args.critic_train_only:
                    actor_train_results = ray.get(actor_model.async_train(rollout_id, rollout_data_ref))
                    train_perf_log = next((r for r in actor_train_results if isinstance(r, dict)), None)
                else:
                    train_perf_log = None
                ray.get(critic_train_handle)
            else:
                actor_train_results = ray.get(actor_model.async_train(rollout_id, rollout_data_ref))
                train_perf_log = next((r for r in actor_train_results if isinstance(r, dict)), None)

        if should_run_periodic_action(rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout):
            save(rollout_id)

        offload_train(rollout_id)
        if args.offload_rollout:
            ray.get(rollout_manager.onload_weights.remote())

        t0 = time.time()
        if not args.critic_train_only:
            actor_model.update_weights()
        update_weights_time = time.time() - t0

        if args.offload_rollout:
            ray.get(rollout_manager.onload_kv.remote())

        if rollout_log:
            if train_perf_log:
                rollout_log = {**rollout_log, **{k: v for k, v in train_perf_log.items() if k not in rollout_log}}

            rollout_log["perf/update_weights_time"] = update_weights_time

            train_t = rollout_log.get("perf/train_time", 0.0)
            if train_t > 0:
                known_sub = sum(rollout_log.get(k, 0.0) for k in [
                    "perf/ref_log_probs_time", "perf/log_probs_time", "perf/actor_train_time",
                ])
                rollout_log["perf/other_train_time"] = max(train_t - known_sub, 0.0)

            wait_t = rollout_log.get("perf/train_wait_time", 0.0)
            if wait_t > 0 or train_t > 0:
                rollout_log["perf/step_time"] = wait_t + train_t + update_weights_time

            logging_utils.log(args, rollout_log, step_key="rollout/step")

        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch):
            eval_log = ray.get(rollout_manager.eval.remote(rollout_id))
            if eval_log:
                logging_utils.log(args, eval_log, step_key="eval/step")

    Timer().end("train_loop")
    perf_logger.info(f"train loop perf: {Timer().log_dict()}")
    Timer().reset()
    actor_model.dispose()
    ray.get(rollout_manager.dispose.remote())
    finish_tracking(args)


if __name__ == "__main__":
    args = parse_args()
    train(args)
