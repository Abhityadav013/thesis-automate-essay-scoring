"""Test collection rules for the public release.

Most tests are synthetic and need no data, model weights or earlier run outputs. The tests listed in
LOCAL_ARTIFACT_TESTS read local inputs that this repository does not distribute: the prepared PERSUADE
and ELLIPSE partitions, the pinned DeBERTa files, the protocol documents hashed by the runners, or the
outputs of the original runs. They are skipped unless AES_RUN_LOCAL_ARTIFACT_TESTS=1 is set. Several
compare against the original runs' exact hashes and predictions, so they are expected to fail against
artifacts regenerated elsewhere.
"""
import os

import pytest

LOCAL_ARTIFACT_TESTS = {
    'tests/dec2026/test_analysis_inputs.py::test_accepted_manifests_parse_with_full_counts',
    'tests/dec2026/test_analysis_inputs.py::test_discourse_effects_join_to_immutable_essay_metadata',
    'tests/dec2026/test_analysis_inputs.py::test_ellipse_tables_join_and_refuse_misaligned_partition',
    'tests/dec2026/test_analysis_inputs.py::test_persuade_test_source_tables_join',
    'tests/dec2026/test_analysis_inputs.py::test_persuade_validation_source_tables_join',
    'tests/dec2026/test_analysis_run.py::test_end_to_end_run_verify_figures_on_synthetic',
    'tests/dec2026/test_bundle01_common.py::test_development_loader_respects_approved_membership',
    'tests/dec2026/test_bundle01_common.py::test_spec_hashes_include_a3',
    'tests/dec2026/test_discourse.py::test_m2_rejects_changed_artifact_identity',
    'tests/dec2026/test_discourse.py::test_m2_source_matches_run001_and_decomposes_exactly',
    'tests/dec2026/test_discourse.py::test_pilot_pool_is_validation_only_and_excludes_duplicate',
    'tests/dec2026/test_discourse.py::test_real_validation_eligibility_has_all_categories',
    'tests/dec2026/test_discourse.py::test_score_and_summarise_pilot_plumbing',
    'tests/dec2026/test_discourse_final.py::test_accepted_panel_counts_verified',
    'tests/dec2026/test_discourse_final.py::test_full_path_with_fake_models',
    'tests/dec2026/test_discourse_final.py::test_jobs_deterministic_and_hash_checked',
    'tests/dec2026/test_ellipse_adapters.py::test_controls_fit_on_ellipse_train_only',
    'tests/dec2026/test_ellipse_adapters.py::test_direct_transfer_reports_rank_metrics_only',
    'tests/dec2026/test_ellipse_adapters.py::test_frozen_membership_and_test_gate',
    'tests/dec2026/test_ellipse_adapters.py::test_mode_identity_mismatch_is_rejected',
    'tests/dec2026/test_ellipse_adapters.py::test_model_inputs_are_ids_and_text_only',
    'tests/dec2026/test_ellipse_adapters.py::test_output_paths_separate_and_immutable',
    'tests/dec2026/test_ellipse_adapters.py::test_target_mode_perfect_predictions_and_alignment',
    'tests/dec2026/test_m3_encoder.py::test_checkpoint_identity_rejects_other_directories',
    'tests/dec2026/test_m3_encoder.py::test_real_checkpoint_multi_chunk_embedding',
    'tests/dec2026/test_m3_encoder.py::test_real_checkpoint_weights_are_the_original_pretrained_tensors',
    'tests/dec2026/test_m3_encoder.py::test_resumable_shards_cap_and_cache_mismatch',
    'tests/dec2026/test_run002.py::test_frozen_partitions_disjoint_and_sized',
    'tests/dec2026/test_run002.py::test_prediction_frame_native_conversion',
    'tests/dec2026/test_run002.py::test_split_overlap_detected',
    'tests/dec2026/test_run002.py::test_standardiser_is_training_only',
    'tests/dec2026/test_run003.py::test_historical_test_predictions_are_frozen',
    'tests/dec2026/test_run003.py::test_identities_bind_to_files',
    'tests/dec2026/test_run003.py::test_independent_ellipse_metrics_match_adapter_on_accepted_validation_predictions',
    'tests/dec2026/test_run003.py::test_m1_path_reproduces_run001_validation_predictions',
    'tests/dec2026/test_run003.py::test_m3_path_reproduces_run001_validation_predictions',
    'tests/dec2026/test_run003.py::test_m4_model_rejects_wrong_hash',
    'tests/dec2026/test_run003.py::test_mode_separation_and_scale',
    'tests/dec2026/test_run003.py::test_persuade_test_loader_complete_and_aligned',
    'tests/dec2026/test_run003.py::test_target_m4_path_reproduces_run002_validation_predictions',
}


def pytest_collection_modifyitems(config, items):
    if os.environ.get('AES_RUN_LOCAL_ARTIFACT_TESTS') == '1':
        return
    skip = pytest.mark.skip(reason='needs local data/run artifacts not distributed; set AES_RUN_LOCAL_ARTIFACT_TESTS=1')
    for item in items:
        if item.nodeid in LOCAL_ARTIFACT_TESTS:
            item.add_marker(skip)
