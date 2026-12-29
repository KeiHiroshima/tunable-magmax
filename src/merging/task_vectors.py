import json
import random
from logging import getLogger
from pathlib import Path

import torch

from src.config import get_zeroshot_checkpoint
from src.datasets.common import get_task_classes
from src.datasets.registry import get_dataset
from src.merging.core_space import result_name
from src.merging.similarity import (
    FeatureCost,
    compute_cosine_similarity,
    compute_mmd_similarity,
    compute_otdd_similarity,
    count_labels,
)
from src.merging.task_vector import TaskVector
from src.merging.ties import merge_methods, state_dict_to_vector, vector_to_state_dict
from src.modeling import ImageEncoder
from src.utils import derive_seed, is_freezed_parameter



# NOTE: no import-time configuration here on purpose. `pretrained_checkpoint`
# used to be a module-level global derived from parse_arguments(), which made
# importing any merge function parse sys.argv. The two functions that need it
# now take it as a parameter (defaulting to the same value derived from the
# args they were already given), so the dependency is visible at the call site.
logger = getLogger("root")


def merge_rnd_mix(task_vectors):
    """Randomly mix multiple task vectors together."""
    if len(task_vectors) < 2:
        return task_vectors[0]

    with torch.no_grad():
        new_vector = {}
        for key in task_vectors[0].vector:
            _rand_indices = torch.randint(
                0, len(task_vectors), task_vectors[0].vector[key].shape
            )
            new_vector[key] = task_vectors[0].vector[key] * (_rand_indices == 0)
            for i in range(1, len(task_vectors)):
                new_vector[key] += task_vectors[i].vector[key] * (_rand_indices == i)

    return TaskVector(vector=new_vector)


def merge_max_abs(task_vectors):
    """Mix multiple task vectors together by highest parameter value."""
    if len(task_vectors) < 2:
        return task_vectors[0]

    with torch.no_grad():
        new_vector = {}

        # Iterate over keys in the first task vector
        for key in task_vectors[0].vector:
            # Get the initial tensor for the current key
            max_abs_tensor = task_vectors[0].vector[key]

            # Iterate over the remaining task vectors
            for task_vector in task_vectors[1:]:
                current_tensor = task_vector.vector[key]

                # Update max_abs_tensor to keep the element-wise maximum absolute values
                max_abs_tensor = torch.where(
                    current_tensor.abs() >= max_abs_tensor.abs(),
                    current_tensor,
                    max_abs_tensor,
                )

            # Assign the final tensor to the new_vector dictionary
            new_vector[key] = max_abs_tensor

    return TaskVector(vector=new_vector)


def mask_and_merge_by_weights(task_vectors, weights_each_task, *, seed):
    """Masked MAGMAX merge given a fixed per-task weight vector (summing to 1).

    Extracted from the old merge_max_abs_masked_with_targetdata's tail: this
    half of that function only ever used task_vectors and weights_each_task,
    never anything vision-specific (ImageEncoder, class_order, ...) — that
    lives in the *other* half, now compute_preference_weights.
    Pulled out so a non-vision caller can supply weights_each_task some other
    way (e.g. directly from a target environment's known task distribution)
    without duplicating this ~200-line tensor-masking routine.

    `seed` fixes the tie-breaking draws below — which elements a task gives up
    when it wins more than its budget, and where the leftovers go (Algorithm 1
    lines 6 and 12). They used to come from the process-wide RNGs, which made
    the merged model depend on how much randomness had already been consumed:
    merging for the fifth target environment gave one model in a full run and
    a different one in a run that resumed after four finished targets. Callers
    pass a seed derived from the run seed and the target environment, so a
    given (run, target) always merges to the same model.

    A task that has reached its budget no longer competes for the elements
    others give up, so that fewer elements are left to the final random fill
    (docs/random_assignment_fix_plan.md). That fill is what num_unaligned
    counts; num_params_all counts the elements of the merged (non-frozen) keys.
    """
    assert abs(sum(weights_each_task) - 1) <= 1e-6, (
        f"weights_each_task must sum to 1, got {sum(weights_each_task)}"
    )
    generator = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)

    with torch.no_grad():
        new_vector = {}
        num_unaligned_accum_dict = {
            f"task_{i + 1}": 0 for i in range(len(task_vectors))
        }
        # Only the keys that are merged: frozen keys are skipped below.
        num_params_all = 0

        for _, key in enumerate(task_vectors[0].vector):
            num_elements = task_vectors[0].vector[key].numel()

            if is_freezed_parameter([tv.vector[key] for tv in task_vectors]):
                new_vector[key] = torch.zeros_like(task_vectors[0].vector[key])
                continue
            num_params_all += num_elements

            exact_shares = [num_elements * weight for weight in weights_each_task]
            elements_per_task_list = [int(share) for share in exact_shares]
            # The remainder goes to tasks with a positive weight, largest
            # fractional part first, so a zero-weight task keeps a zero budget.
            remainder = num_elements - sum(elements_per_task_list)
            by_fraction = sorted(
                (j for j, weight in enumerate(weights_each_task) if weight > 0),
                key=lambda j: exact_shares[j] - elements_per_task_list[j],
                reverse=True,
            )
            for j in by_fraction[:remainder]:
                elements_per_task_list[j] += 1
            assert sum(elements_per_task_list) == num_elements
            assert all(
                b == 0
                for b, weight in zip(elements_per_task_list, weights_each_task)
                if weight == 0
            )

            # Stack all tensors for the current key
            all_tensors = torch.stack(
                [
                    tv.vector[key]
                    if elements_per_task_list[i] > 0
                    else torch.zeros_like(tv.vector[key])
                    for i, tv in enumerate(task_vectors)
                ]
            )
            if all_tensors.dim() == 1:
                all_tensors = all_tensors[:, None]

            logger.debug(f"{key} elements_per_task_list: {elements_per_task_list}")
            logger.debug(f"Shape of all_tensors: {all_tensors.shape}")

            # Get top absolute values and their corresponding task indices
            _, task_indices = torch.topk(all_tensors.abs(), k=1, dim=0)

            # Initial winners are the tasks with the highest absolute value
            winner_indices = task_indices[0]

            # Iterate downwards from the last task to the second task (task_id=1)
            for i in range(len(task_vectors) - 1, -1, -1):
                # Mask for elements won by the current task
                is_winner = winner_indices == i
                num_won = is_winner.sum().item()
                elements_per_task = elements_per_task_list[i]

                if num_won > elements_per_task:
                    logger.debug(
                        f"Key: {key}, Task {i} won {num_won} elements > {elements_per_task}"
                    )

                    if i > 0:
                        # Indices of elements won by this task
                        won_indices = torch.where(is_winner.flatten())[0]

                        # Randomly choose which ones to drop
                        num_to_drop = num_won - elements_per_task
                        perm = torch.randperm(won_indices.numel(), generator=generator)
                        drop_indices_local = perm[:num_to_drop]
                        indices_to_drop = won_indices[drop_indices_local]

                        # Find the best replacement from prior tasks
                        prior_tensors = all_tensors[:i, ...].flatten(start_dim=1)

                        prior_abs_at_drop = prior_tensors[:, indices_to_drop].abs()

                        # Prior tasks already at their budget do not compete.
                        # If all of them are, torch.max returns the first
                        # index: task 1 takes them and gives them up at i == 0.
                        num_won_each = torch.bincount(
                            winner_indices.flatten(), minlength=len(task_vectors)
                        ).tolist()
                        prior_abs_at_drop[
                            [j for j in range(i) if num_won_each[j] >= elements_per_task_list[j]]
                        ] = -1

                        # Find new winners from prior tasks
                        _, new_winners_local = torch.max(prior_abs_at_drop, dim=0)

                        # Update winner_indices for the dropped positions
                        original_shape_indices = torch.unravel_index(
                            indices_to_drop, all_tensors[0].shape
                        )
                        winner_indices[original_shape_indices] = new_winners_local
                    elif i == 0:
                        logger.debug(
                            "reassign elements in the first task vector to not enough elements from other task vectors"
                        )
                        # Indices of elements won by this task
                        won_indices = torch.where(is_winner.flatten())[0]

                        # Randomly choose which ones to drop
                        num_to_drop = num_won - elements_per_task
                        perm = torch.randperm(won_indices.numel(), generator=generator)
                        drop_indices_local = perm[:num_to_drop]
                        indices_to_drop = won_indices[drop_indices_local]

                        # Find the replacement candidates from other tasks
                        prior_tensors = all_tensors[1:, ...].flatten(start_dim=1)
                        prior_tensors_at_drop = prior_tensors[:, indices_to_drop]

                        # Find new winners from other tasks if other task vectors are not taken elements as much as elements_per_task[task_index]
                        num_elements_needed = [
                            elements_per_task_list[j]
                            - (winner_indices == j).sum().item()
                            for j in range(1, len(task_vectors))
                        ]  # length: num_tasks-1

                        new_winners_local = torch.zeros_like(indices_to_drop)
                        pool_selected_indices = set()

                        # Only the tasks short of their budget compete, and each
                        # leaves once its turn is over (j below counts down), so
                        # task j is compared with the needy tasks 2..j+2 only.
                        abs_at_drop = prior_tensors_at_drop.abs()
                        abs_at_drop[
                            [j for j, need in enumerate(num_elements_needed) if need <= 0]
                        ] = -1
                        # winner_indices_local and j index are relative task_id: task2=0,...,taskN=N-2

                        num_actual_aligned = [
                            0 for _ in range(len(num_elements_needed))
                        ]
                        for j, num_needed in zip(
                            range(len(num_elements_needed) - 1, -1, -1),
                            reversed(num_elements_needed),
                        ):
                            if num_needed > 0:
                                _, winner_indices_local = torch.max(abs_at_drop, dim=0)
                                candidates_indices = torch.where(
                                    winner_indices_local == j
                                )[0]

                                # check if candidates_indices is in pool_selected_indices
                                candidates_indices = torch.tensor(
                                    [
                                        idx
                                        for idx in candidates_indices.tolist()
                                        if idx not in pool_selected_indices
                                    ]
                                )

                                if len(candidates_indices) > num_needed:
                                    perm_ = torch.randperm(
                                        len(candidates_indices), generator=generator
                                    )
                                    selected_indices = candidates_indices[
                                        perm_[:num_needed]
                                    ].tolist()
                                    num_actual_aligned[j] = num_needed

                                else:
                                    selected_indices = candidates_indices.tolist()
                                    num_actual_aligned[j] = len(selected_indices)

                                # Task j's turn is over: what it left goes to
                                # the next needy task down at the next turn.
                                abs_at_drop[j] = -1

                                new_winners_local[selected_indices] = (
                                    j + 1
                                )  # this is tv index, task 2 = 1
                                pool_selected_indices.update(set(selected_indices))

                        indices_unselected = set(
                            list(range(len(indices_to_drop)))
                        ).difference(
                            pool_selected_indices,
                        )

                        for j, (num_aligned, num_needed) in enumerate(
                            zip(num_actual_aligned, num_elements_needed)
                        ):
                            if num_aligned < num_needed:
                                num_unaligned_accum_dict[f"task_{j + 2}"] += (
                                    num_needed - num_aligned
                                )  # for logging
                                # sorted(), not list(): indices_unselected is
                                # a set, so its iteration order is a hash-table
                                # detail rather than something this code fixes.
                                selected_indices_random = rng.sample(
                                    sorted(indices_unselected),
                                    k=num_needed - num_aligned,
                                )

                                new_winners_local[selected_indices_random] = (
                                    j + 1
                                )  # this is tv index, task 2 = 1

                                pool_selected_indices.update(
                                    set(selected_indices_random)
                                )
                                # update indices_unselected
                                indices_unselected = indices_unselected.difference(
                                    set(selected_indices_random)
                                )

                            elif num_needed == 0:
                                logger.debug(
                                    f"Task idx {j + 1} doesn't need elements any more"
                                )

                        # Update winner_indices for the dropped positions
                        original_shape_indices = torch.unravel_index(
                            indices_to_drop, all_tensors[0].shape
                        )
                        winner_indices[original_shape_indices] = new_winners_local
                    else:
                        raise ValueError("Unexpected task index")
                else:
                    logger.debug(
                        f"Key: {key}, Task {i} won {num_won} elements <= {elements_per_task}"
                    )

            # Gather the final values from the winning tensors
            merged_tensor = all_tensors.gather(0, winner_indices[None, :]).squeeze(0)

            new_vector[key] = merged_tensor

            winner_indices_distribution = [
                (winner_indices == i).sum().item() for i in range(len(task_vectors))
            ]
            logger.debug(
                f"{key} num elements per task:\n winner_indices_distribution: {winner_indices_distribution}, elements_per_task_list: {elements_per_task_list}"
            )
            assert winner_indices_distribution == elements_per_task_list, (
                f"winner_indices_distribution: {winner_indices_distribution}, elements_per_task_list: {elements_per_task_list}"
            )

    return TaskVector(vector=new_vector), num_unaligned_accum_dict, num_params_all


def masked_magmax_by_weights(task_vectors, weights_each_task, *, seed):
    """Tunable MAGMAX's merge step (Algorithm 1): each task supplies a share of
    the merged elements equal to its preference weight.

    Returns (merged TaskVector, diagnostics for the results JSON). Under
    --merge_space core the diagnostics count core-matrix entries."""
    merged_tv, num_unaligned, num_params_all = mask_and_merge_by_weights(
        task_vectors, weights_each_task, seed=seed
    )
    logger.info(f"num_unaligned_accum_dict: {num_unaligned}")
    return merged_tv, {"num_unaligned": num_unaligned, "num_params_all": num_params_all}


def weighted_ties_by_weights(task_vectors, weights_each_task, *, seed):
    """Tunable TIES's merge step: TIES-Merging with every task's say in the
    sign election and in the disjoint mean weighted by its preference weight
    (see ties). Deterministic, so `seed` is unused; it is taken so that both
    preference-weighted merges share one signature (MergeSpec.weighted_fn).

    Returns (merged TaskVector, diagnostics): TIES has none to report."""
    return ties(task_vectors, weights=weights_each_task), {}


def compute_preference_weights(
    task_vectors,
    train_subset_each_task,
    target_data,
    similarity_metric,
    args,
    pretrained_checkpoint,
):
    """The preference vector for one target environment: each task's
    similarity to the target data, normalized to sum to 1.

    `labels` counts the target samples whose class belongs to each task; the
    other metrics compare each task's training subset with the target data,
    the *_embedded ones in the feature space of that task's fine-tuned encoder
    (built from `pretrained_checkpoint` + its task vector)."""
    distance_metric = {
        "labels": count_labels,
        "cosine": compute_cosine_similarity,
        "mmd": compute_mmd_similarity,
        "ot": compute_otdd_similarity,
    }
    similarity_metric_key = similarity_metric.split("_")[0]

    if similarity_metric == "labels":
        preprocess_fn = ImageEncoder(args, keep_lang=True).train_preprocess
        class_order = get_dataset(
            args.dataset,
            preprocess_fn,
            location=args.data_location,
            batch_size=args.batch_size,
            args_=args,
        ).default_class_order
        task_class_dict = {
            i: get_task_classes(class_order, args.n_splits, i)
            for i in range(args.n_splits)
        }

    similarity_score_list = []
    for i, train_subset_onetask in enumerate(train_subset_each_task):
        if similarity_metric == "labels":
            similarity_score = distance_metric[similarity_metric_key](
                target_data, task_class_dict=task_class_dict, task_idx=i
            )
        else:
            if "embedded" in similarity_metric:
                logger.debug(
                    f"Using {similarity_metric_key} similarity with embedded data."
                )
                encoder = task_vectors[i].apply_to(
                    pretrained_checkpoint, scaling_coef=1.0
                )
                feature_cost = FeatureCost(
                    src_embedding=encoder,
                    tgt_embedding=encoder,
                    device=args.device,
                )
            else:
                logger.debug(f"Using {similarity_metric_key} similarity with raw data.")
                feature_cost = None

            similarity_score = distance_metric[similarity_metric_key](
                train_subset_onetask,
                target_data,
                feature_cost=feature_cost,
                device=args.device,
            )
        similarity_score_list.append(similarity_score)

    total_score = sum(similarity_score_list)
    weights_each_task = [score / total_score for score in similarity_score_list]
    logger.debug(f"similarity metric: {similarity_metric}")
    logger.debug(f"similarity_score_list: {similarity_score_list}")
    logger.debug(f"weights_each_task: {weights_each_task}")
    return weights_each_task


def merge_with_targetdata(
    weighted_fn,
    task_vectors,
    train_subset_each_task,
    target_data,
    similarity_metric="cosine",
    args=None,
    pretrained_checkpoint=None,
    core_space=None,
):
    """A preference-weighted merge for one vision target environment: infer the
    preference vector from the target data (compute_preference_weights), then
    merge with `weighted_fn` (a MergeSpec.weighted_fn).

    `core_space` (--merge_space core): the similarity scores — and the
    encoders the *_embedded metrics build — still use the task vectors as
    given; only the merge runs on them rotated into Core Space, so e.g. the
    masked MAGMAX budgets count core-matrix entries.

    The merge's diagnostics (if any) are written to this environment's results
    file, which src/eval.py then adds the accuracies to."""
    # Was a module-level global; derived from the same args as before, so the
    # value is unchanged for every existing caller.
    if pretrained_checkpoint is None:
        pretrained_checkpoint = get_zeroshot_checkpoint(args.model)

    weights_each_task = compute_preference_weights(
        task_vectors,
        train_subset_each_task,
        target_data,
        similarity_metric,
        args,
        pretrained_checkpoint,
    )

    # The seed combines the run and the target environment, so this merge is
    # reproducible and independent of how many targets were merged before it.
    merged_tv, diagnostics = weighted_fn(
        task_vectors if core_space is None else core_space.to_core(task_vectors),
        weights_each_task,
        seed=derive_seed(args.seed, args.target_id),
    )
    if core_space is not None:
        merged_tv = core_space.from_core(merged_tv)

    if args.results_db and diagnostics:
        # Same file src/eval.py writes this environment's accuracies to — it is
        # written first, here, and eval.py merges its own fields in afterwards.
        # Both sides therefore have to spell the path identically: results live
        # under the --merge_fn value, not under the name of this function.
        name = result_name(args.merge_fn, args.merge_space)
        log_dir = Path(args.results_db) / name / args.similarity_metric
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = (
            log_dir
            / f"{name}_lambda{args.coeff}_{similarity_metric}_target{args.target_id}_seed{args.seed}.json"
        )
        existing = json.loads(log_path.read_text()) if log_path.exists() else {}
        existing.update(diagnostics)
        log_path.write_text(json.dumps(existing, indent=4))
        logger.info(f"Saved merge diagnostics to {log_path}")

    return merged_tv, weights_each_task, similarity_metric


def ties(task_vectors, weights=None):
    """TIES-Merging (top-20% pruning, sign elected by mass, disjoint mean).

    With `weights` (one per task vector), Tunable TIES: each task's say in the
    sign election and in the disjoint mean is its weight. Uniform weights give
    plain TIES; tasks weighted 0 take no part and are dropped before the task
    vectors are stacked."""
    if weights is not None:
        kept = [i for i, w in enumerate(weights) if w > 0]
        assert kept, "every task is weighted 0"
        task_vectors = [task_vectors[i] for i in kept]
        weights = [weights[i] for i in kept]
    elif len(task_vectors) < 2:
        return task_vectors[0]

    reset_type = "topk"
    reset_thresh = 20
    resolve = "mass"
    merge = "dis-mean"
    tv_flat_checks = torch.vstack(
        [state_dict_to_vector(tv.vector) for tv in task_vectors]
    )

    logger.info(
        f"Merging with TIES merging: pruning {reset_type}-{reset_thresh}, "
        f"resolve sign by {resolve}, merge by {merge}"
        + (f", task weights {weights}" if weights is not None else "")
    )

    merged_flat_tv = merge_methods(
        reset_type,
        tv_flat_checks,
        reset_thresh=reset_thresh,
        resolve_method=resolve,
        merge_func=merge,
        weight_each_task=weights,
    )
    merged_tv = vector_to_state_dict(
        merged_flat_tv, task_vectors[0].vector, remove_keys=[]
    )

    return TaskVector(vector=merged_tv)
