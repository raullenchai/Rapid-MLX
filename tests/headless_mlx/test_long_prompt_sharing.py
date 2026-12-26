# SPDX-License-Identifier: Apache-2.0
"""Run the tensor-free long-prompt sharing contracts with the headless seam."""

from tests.test_prefill_solo_memory_price import (  # noqa: F401
    sched,
    test_a_large_early_chunk_is_not_evidence_at_the_long_context,
    test_a_step_without_its_own_measurement_is_not_evidence,
    test_completed_long_prefill_replaces_the_scaled_small_chunk,
    test_evidence_is_bounded_and_keeps_the_longest_prompts,
    test_longer_prompt_pays_the_attention_bound_beyond_the_evidence,
    test_measured_price_lets_a_long_prompt_join_a_running_session,
    test_no_evidence_keeps_the_scaled_price,
    test_only_a_first_token_commits_the_evidence,
    test_price_never_drops_below_a_smaller_measured_shape,
    test_repeated_low_samples_keep_the_highest_peak,
    test_smaller_chunk_is_scaled_up_to_a_full_one,
    test_steps_covered_by_a_later_one_are_folded_into_it,
)
from tests.test_scheduler_admission_policy import (  # noqa: F401
    test_decode_stall_bound_is_idle_without_a_decoding_row,
    test_decode_stall_target_doubles_while_long_prompts_are_backed_up,
)
