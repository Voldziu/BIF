# Graph Report - BIF  (2026-11-30)

## Corpus Check
- 179 files · ~131,674 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 40 file(s) not represented in the graph (top: .npy 25, (none) 5, .names 2)

## Summary
- 2122 nodes · 5276 edges · 99 communities (89 shown, 10 thin omitted)
- Extraction: 87% EXTRACTED · 13% INFERRED · 0% AMBIGUOUS · INFERRED: 688 edges (avg confidence: 0.9)
- Token cost: 2,236,668 input · 0 output

## Community Hubs (Navigation)
- BIF Paper Concepts
- Supervisor Deck Findings
- OpenSpec Command Workflows
- L2X Comparison Experiments
- Shared Core Imports
- Paper Reference: MNIST
- Fairness Trade-off Experiments
- Training and Data Loading
- Bit-identical Results Policy
- MNIST Utils and Posthoc Eval
- Scheduler Tests
- Label Leak Indicator
- INVASE Original Code
- INVASE Private Adult
- Run API and Finite Guard
- MNIST Switch Training
- Switch MLP Models
- Report Generation
- Reproduce CLI and Oracle
- Strict Typing Plan
- Hyperparameters and Series Status
- Paper Reference: Table 1
- Reproduction Results Docs
- Core Run and Switch Training
- INVASE Fair Adult
- Reproduce Runner
- Refactor CLI Design
- Paper Cell Matrix
- Table 1 Synthetic Results
- Comparison Methods README
- Reproduce-paper Change
- Memory-budget Scheduler Design
- Tune-val Change Design
- Tune-val Tests
- Compliance Criterion
- Validation Grid and Winner
- Runner Tests
- Code Quality Specs
- Results Store and Tuning
- Paper-experiments Spec (PL)
- MNIST Point/Sample Estimators
- Memory Estimation
- INVASE PyTorch Port
- pe vs samp Conclusions
- Process Pool Execution
- Test Reference and Run API
- Reproducibility Spec
- Evaluation Metrics
- Report Tests
- INVASE Actor-Critic
- Paper-reproduction Spec Deltas
- FC Network and Typing Bugs
- Packaging and CLI Specs
- Known Code-vs-paper Problems
- Orange-skin Checkpoint Fix
- L2X MNIST Explain
- Checkpoint Resolution
- inst-pe KL and NaN Fix
- Cells and Recompute Tests
- Regression References
- Seeded Multi-run Plan
- L2X MNIST Patch Experiment
- Packaging Modernization Change
- Oracle Upper Bound
- INVASE Training Loop
- Synthetic Data Generation
- INVASE MNIST Model
- numpy/torch Compat Change
- Report Val Row Requirements
- Logging Spec
- Strict Typing Change
- Memory Calibration Tasks
- Seeded Multi-run Specs
- Smoke Tests
- Validation Split Tests
- INVASE MNIST Experiment
- Pre-commit Config
- Label Leakage Design
- bif-mnist Spec Requirements
- Hyperparams: orange_skin
- Hyperparams: adult_short
- Hyperparams: credit
- Hyperparams: intrusion
- Hyperparams: nonlinear_additive
- Hyperparams: subtract
- Hyperparams: syn4
- Hyperparams: syn5
- Hyperparams: syn6
- Hyperparams: xor
- Quality Gates Requirements
- Sampling Without KL Guard
- OpenSpec Config
- Console Log Filter
- INVASE Synthetic Run Script
- pyproject Package Name

## God Nodes (most connected - your core abstractions)
1. `Cell` - 40 edges
2. `RunSpec` - 39 edges
3. `execute()` - 38 edges
4. `BIF paper: Bayesian Importance of Features (Adamczewski, Harder, Park; arXiv 2010.13872v2)` - 32 edges
5. `read_records()` - 31 edges
6. `base_hparams()` - 30 edges
7. `hp_hash()` - 27 edges
8. `get_data()` - 25 edges
9. `render()` - 24 edges
10. `Explore mode (thinking partner, never implements)` - 23 edges

## Surprising Connections (you probably didn't know these)
- `featimp.test_pruned_syn: mcc undefined for non-synthetic datasets` --references--> `test_pruned_syn()`  [EXTRACTED]
  REFACTOR_PROBLEMS.md → src/bif/featimp.py
- `Importance network width 200 vs 20 in the authors' 2020 code` --references--> `Model_switchlearning`  [EXTRACTED]
  REFACTOR_PROBLEMS.md → src/bif/models/switch_MLP.py
- `Paper cell matrix (Tab. 1, 2, 4 cells; excludes intrusion and Diabetes)` --references--> `build_matrix()`  [INFERRED]
  openspec/changes/archive/2026-11-14-reproduce-paper-bif-results/specs/paper-reproduction/spec.md → src/bif/reproduce/cells.py
- `Tuning of ROZNICA cells (--tune, lr x alpha x epochs grid on seed 0)` --references--> `run_tune()`  [INFERRED]
  openspec/changes/archive/2026-11-14-reproduce-paper-bif-results/specs/paper-reproduction/spec.md → src/bif/reproduce/cli.py
- `Paper Fig. 2 / Appendix C: global Dirichlet weights, mean, sigma and sum of sigma (informational)` --references--> `_fig2()`  [INFERRED]
  openspec/changes/archive/2026-11-14-reproduce-paper-bif-results/specs/paper-reproduction/spec.md → src/bif/reproduce/report.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Behavior-preservation safeguards of the refactor changes** — openspec_changes_archive_2026_10_25_modernize_packaging_logging_design_decision_equivalence, openspec_changes_archive_2026_10_25_modernize_packaging_logging_design_reference_result, openspec_changes_archive_2026_10_25_modernize_packaging_logging_specs_code_quality_spec_smoke_test, openspec_changes_archive_2026_10_25_modernize_packaging_logging_specs_reproducibility_spec_computation_invariance, openspec_changes_archive_2026_10_26_enforce_strict_typing_design_decision_annotations_only_verification [INFERRED 0.85]
- **Seeded multi-run flow (seeds, artifact names, CSV rows, summary line)** — openspec_changes_archive_2026_10_26_seeded_multi_run_design_decision_main_run_once_loop, openspec_changes_archive_2026_10_26_seeded_multi_run_design_decision_seed_suffix, openspec_changes_archive_2026_10_26_seeded_multi_run_design_decision_seed_csv_column, openspec_changes_archive_2026_10_26_seeded_multi_run_design_decision_std_ddof1, openspec_changes_archive_2026_10_26_seeded_multi_run_specs_reproducibility_spec_series_summary [INFERRED 0.85]
- **Leaf-to-core strict typing migration steps** — openspec_changes_archive_2026_10_26_enforce_strict_typing_design_decision_inverted_strategy, openspec_changes_archive_2026_10_26_enforce_strict_typing_tasks_task_1_2, openspec_changes_archive_2026_10_26_enforce_strict_typing_tasks_task_2_1, openspec_changes_archive_2026_10_26_enforce_strict_typing_tasks_task_2_2, openspec_changes_archive_2026_10_26_enforce_strict_typing_tasks_task_2_3, openspec_changes_archive_2026_10_26_enforce_strict_typing_tasks_task_2_4, openspec_changes_archive_2026_10_26_enforce_strict_typing_tasks_task_2_5, openspec_changes_archive_2026_10_26_enforce_strict_typing_tasks_task_2_6, openspec_changes_archive_2026_10_26_enforce_strict_typing_tasks_task_2_7 [INFERRED 0.85]
- **Three paper-code bugs that together produce the NaN artifact** — openspec_changes_archive_2026_11_15_fix_inst_pe_kl_and_nan_guard_proposal_paper_bug_pe_local_kl_global_formula, openspec_changes_archive_2026_11_15_fix_inst_pe_kl_and_nan_guard_proposal_paper_bug_annealing_rate_from_epoch, openspec_changes_archive_2026_11_15_fix_inst_pe_kl_and_nan_guard_proposal_paper_bug_create_rank_overwrites_tiebreak [EXTRACTED 1.00]
- **Single g-checkpoint assignment with validation and stale-result invalidation** — openspec_changes_archive_2026_11_15_fix_orange_skin_checkpoint_design_g_checkpoints_map_module, openspec_changes_archive_2026_11_15_fix_orange_skin_checkpoint_design_checkpoint_data_compatibility_test, openspec_changes_archive_2026_11_15_fix_orange_skin_checkpoint_design_g_checkpoint_record_field_and_stale_filter, openspec_changes_archive_2026_11_15_fix_orange_skin_checkpoint_design_fig2_newest_record_per_seed [INFERRED 0.85]
- **bif-reproduce pipeline: cell matrix, parallel runner, resumable store, criterion, tuning, report** — openspec_changes_archive_2026_11_14_reproduce_paper_bif_results_specs_paper_reproduction_spec_paper_cell_matrix, openspec_changes_archive_2026_11_14_reproduce_paper_bif_results_specs_paper_reproduction_spec_parallel_runs_jobs, openspec_changes_archive_2026_11_14_reproduce_paper_bif_results_specs_paper_reproduction_spec_store_and_resume_results, openspec_changes_archive_2026_11_14_reproduce_paper_bif_results_specs_paper_reproduction_spec_compliance_criterion, openspec_changes_archive_2026_11_14_reproduce_paper_bif_results_specs_paper_reproduction_spec_tuning_of_outlier_cells, openspec_changes_archive_2026_11_14_reproduce_paper_bif_results_specs_paper_reproduction_spec_comparison_report [INFERRED 0.85]
- **Memory-budgeted scheduling flow: estimate, LPT order, fresh process, measurement** — openspec_changes_optimize_reproduce_runtime_design_decision_1_memory_estimate, openspec_changes_optimize_reproduce_runtime_design_decision_2_scheduler, openspec_changes_optimize_reproduce_runtime_design_decision_3_lpt_order, openspec_changes_optimize_reproduce_runtime_design_decision_4_fresh_process_measurement [INFERRED 0.85]
- **Optional record fields kept outside the resume key (group measurement, leakage indicator)** — openspec_changes_optimize_reproduce_runtime_design_decision_4_fresh_process_measurement, openspec_changes_optimize_reproduce_runtime_specs_paper_reproduction_spec_req_pomiar_czasu_i_pamieci_grupy, openspec_changes_variant_configs_table1_design_decision_5_leak_indicator_in_runner, openspec_changes_variant_configs_table1_specs_paper_reproduction_spec_req_wskaznik_wycieku, openspec_specs_paper_reproduction_spec_req_zapis_wznawianie [INFERRED 0.85]
- **Validation-based variant tuning flow (--tune-val): split, grids, winner, report** — openspec_changes_variant_configs_table1_design_decision_1_validation_split_flag, openspec_changes_variant_configs_table1_design_decision_2_authors_grids_per_variant, openspec_changes_variant_configs_table1_design_decision_3_winner_selection, openspec_changes_variant_configs_table1_design_decision_6_report, openspec_changes_variant_configs_table1_specs_paper_reproduction_spec_req_strojenie_wariantow_na_walidacji [INFERRED 0.85]
- **Three bugs that together produce the inst-pe kl_term=1 NaN artefact** — refactor_problems_pe_local_kl_global_formula, refactor_problems_annealing_from_epoch, refactor_problems_ties_and_nan_ranking [EXTRACTED 1.00]
- **Evidence that the published code is not the code behind the paper's numbers** — refactor_problems_wrong_g_orange_skin, refactor_problems_pe_kl_nan_artefact, docs_reproduction_wnioski_f31_global_eval_real_data, docs_reproduction_wnioski_f31_missing_hyperparams [EXTRACTED 1.00]
- **Quality gates guarding result invariance during refactor and typing** — docs_superpowers_specs_2026_10_24_bif_refactor_design_xor_seed0_reference, docs_superpowers_specs_2026_10_24_bif_refactor_design_code_quality, docs_superpowers_specs_2026_10_26_bif_typing_design_mypy_strict, docs_superpowers_plans_2026_10_26_bif_typing_ast_check_script, readme_per_machine_reference [INFERRED 0.85]
- **OpenSpec change lifecycle: explore, propose, apply, sync, archive and update** — claude_commands_opsx_explore_explore_mode, claude_commands_opsx_propose_propose_workflow, claude_commands_opsx_apply_apply_workflow, claude_commands_opsx_sync_sync_workflow, claude_commands_opsx_archive_archive_workflow, claude_commands_opsx_update_update_workflow [INFERRED 0.85]
- **Planning-only guardrails: explore, propose and update never edit code** — claude_commands_opsx_explore_dont_implement_guardrail, claude_commands_opsx_propose_planning_boundary, claude_commands_opsx_update_planning_artifacts_only_guardrail [INFERRED 0.85]
- **Delta spec merge: ADDED, MODIFIED, REMOVED and RENAMED operations applied onto the main spec** — claude_commands_opsx_propose_delta_spec_artifact, claude_commands_opsx_sync_added_requirements, claude_commands_opsx_sync_modified_requirements, claude_commands_opsx_sync_removed_requirements, claude_commands_opsx_sync_renamed_requirements, claude_commands_opsx_sync_main_spec [EXTRACTED 1.00]
- **BIF training pipeline (Fig. 1): Dirichlet importance sample, element-wise reweighting, frozen model g, variational update** — docs_paper_2010_13872v2_importance_vector, docs_paper_2010_13872v2_importance_network, docs_paper_2010_13872v2_elementwise_reweighting, docs_paper_2010_13872v2_model_g, docs_paper_2010_13872v2_dirichlet_prior_posterior, docs_paper_2010_13872v2_elbo_objective [EXTRACTED 1.00]
- **Benchmark methods compared with BIF in Tables 1-2 and Fig. 3 (LIME, SHAP, L2X, INVASE)** — docs_paper_2010_13872v2_bif, docs_paper_2010_13872v2_lime, docs_paper_2010_13872v2_shap, docs_paper_2010_13872v2_l2x, docs_paper_2010_13872v2_invase [EXTRACTED 1.00]
- **Divergence-based explainability trade-off studies (privacy and fairness)** — docs_paper_2010_13872v2_closed_form_dirichlet_kl, docs_paper_2010_13872v2_privacy_tradeoff, docs_paper_2010_13872v2_fairness_tradeoff, docs_paper_2010_13872v2_dp_sgd, docs_paper_2010_13872v2_tonk_2018 [EXTRACTED 1.00]
- **Fairness vs feature importance: train classifier, save weights, learn importance** — experiments_trade_offs_vfairness_weight_readout, experiments_trade_offs_readme_classifier_weights_files, experiments_trade_offs_pytorch_fair_models, experiments_trade_offs_readme_fairness_vs_feature_importance [EXTRACTED 1.00]
- **Defects of the published code that explain why the paper's numbers were not reproduced** — presentations_2026_11_23_reprodukcja_bif_reprodukcja_bif_defect_pe_kl_nan, presentations_2026_11_23_reprodukcja_bif_reprodukcja_bif_defect_wrong_g_syn2, presentations_2026_11_23_reprodukcja_bif_reprodukcja_bif_defect_global_eval_missing, presentations_2026_11_23_reprodukcja_bif_reprodukcja_bif_published_code_not_source_of_numbers [EXTRACTED 1.00]
- **Remaining differences from the paper: label leak, unfrozen g, understated sigma** — presentations_2026_11_23_reprodukcja_bif_reprodukcja_bif_cause_s_encodes_y, presentations_2026_11_23_reprodukcja_bif_reprodukcja_bif_cause_g_not_frozen, presentations_2026_11_23_reprodukcja_bif_reprodukcja_bif_cause_understated_sigma [EXTRACTED 1.00]

## Communities (99 total, 10 thin omitted)

### Community 0 - "BIF Paper Concepts"
Cohesion: 0.07
Nodes (61): BIF paper: Bayesian Importance of Features (Adamczewski, Harder, Park; arXiv 2010.13872v2), Adult dataset, Algorithm 1: Global BIF, Algorithm 2: Local BIF, Ancona et al. (2017): unified view of gradient-based attribution methods, Bayesian Importance of Features (BIF), Candes et al. (2016): model-free knockoffs for variable selection, Charnes et al. (1988): Shapley value generalizations (+53 more)

### Community 1 - "Supervisor Deck Findings"
Cohesion: 0.06
Nodes (59): Reprodukcja BIF: supervisor-meeting deck of 23.11.2026 (13 slides), Accuracy on the k best features (global importance, Table 2), adult dataset (Table 2), Cell agreement criterion: |mean - paper| <= max(2 sigma, threshold); threshold 0.02 MCC, 0.01 accuracy, BIF global variant (global feature importance), BIF local (instance-wise) variant, Bayesian Importance of Features (BIF) paper, arXiv:2010.13872v2 (Section 5 reproduced), BIF point-estimate variant (pe, e.g. inst-pe) (+51 more)

### Community 2 - "OpenSpec Command Workflows"
Cohesion: 0.06
Nodes (51): opsx/apply.md (OPSX: Apply command), Apply workflow (implement tasks of a change), Change selection step (infer, auto-select or prompt; announce 'Using change'), openspec CLI (Bash(openspec:*), required by every workflow), openspec instructions <artifact-id|apply|archive|specs> --change <name> --json, openspec list --json / --specs (changes and capabilities), openspec status --change <name> --json, Operation guidance (optional advisory input to apply and archive) (+43 more)

### Community 3 - "L2X Comparison Experiments"
Cohesion: 0.05
Nodes (25): compute_median_rank(), create_data(), create_rank(), invase_style_analysis(), L2X(), load_data(), main(), run_experiment() (+17 more)

### Community 4 - "Shared Core Imports"
Cohesion: 0.09
Nodes (14): dp_sgd_backward(), expand_vector(), main(), parse(), loss_function(), Classifier, Feature_Importance_Model, Feedforward (+6 more)

### Community 5 - "Paper Reference: MNIST"
Cohesion: 0.07
Nodes (45): sigma, source, value, sigma, source, value, sigma, source (+37 more)

### Community 6 - "Fairness Trade-off Experiments"
Cohesion: 0.07
Nodes (23): ReadMe.pdf: how to run the privacy and fairness trade-off experiments, Baseline classifier without fairness constraints (train_baseline, baseline_clf.npz), Classifier weight files baseline_clf.npz and fair_clf_<T_iter>.npz, autodp 0.1.1, sdgym 0.2.0, shap 0.35.0, tensorflow 2.2.0 and Keras 2.3.1, torch 1.5.0 (torchvision 0.6.0) (+15 more)

### Community 7 - "Training and Data Loading"
Cohesion: 0.11
Nodes (13): synthetic_data_loader(), load_adult(), load_adult_short(), load_covtype(), load_credit(), load_intrusion(), undersample(), get_args() (+5 more)

### Community 8 - "Bit-identical Results Policy"
Cohesion: 0.12
Nodes (32): adult local-params peak: 13,064 → 10,997 → 3,285 MB, Effect measurement of the full base matrix (task 5.3): 75 → 13.3 min, featimp.test_get_switches, featimp.train_switches, Model_switchlearning.importance(x) returning (phi, S, pre_phi), tests/test_recompute_saved.py (BIF_SLOW=1), Freeze fc1, fc2, fc4 of g via requires_grad=False instead of zeroing hooks, torch.no_grad() in featimp.test_get_switches (+24 more)

### Community 9 - "MNIST Utils and Posthoc Eval"
Cohesion: 0.11
Nodes (13): BinarizedTestClassifier, main(), test_posthoc_acc(), train_test_classifier(), BinarizedMnistDataset, hard_select_data(), load_mnist_data(), load_two_label_mnist_data() (+5 more)

### Community 10 - "Scheduler Tests"
Cohesion: 0.12
Nodes (21): dying_group(), dying_nonlinear_group(), fake_group(), log(), peak(), run_fake(), spec(), starts() (+13 more)

### Community 11 - "Label Leak Indicator"
Cohesion: 0.11
Nodes (17): generate_additive_labels(), generate_data(), generate_orange_labels(), generate_XOR_labels(), expected_suff_stats(), KL_Bern(), KL_Dir(), L2dist() (+9 more)

### Community 12 - "INVASE Original Code"
Cohesion: 0.09
Nodes (11): generate_dataset(), generate_ground_truth(), generate_x(), generate_y(), main(), load_data(), main(), shuffle_data() (+3 more)

### Community 13 - "INVASE Private Adult"
Cohesion: 0.09
Nodes (11): AdultDataset, aggregate_global_importance(), do_featimp_exp(), get_adult_dataloaders(), ImportedDPClassifier, Invase, invase_select_data(), main() (+3 more)

### Community 14 - "Run API and Finite Guard"
Cohesion: 0.11
Nodes (22): Minimal refactor of bif.run: build_args, compute_switches, evaluate, run_multi_k, Feature-importance switches S (local per instance or global vector, Dirichlet based), One switch training evaluated for several k (Tab. 2 and Tab. 4), NonFiniteSwitchesError guard in bif.run.compute_switches (torch.isfinite on S), apply_params(), build_args(), evaluate(), get_args() (+14 more)

### Community 15 - "MNIST Switch Training"
Cohesion: 0.09
Nodes (12): do_featimp_exp(), local_switch_eval(), main(), make_parser(), parse_args(), train_selector(), BigBinarizedMnistNet, BigMnistPatchSelector (+4 more)

### Community 16 - "Switch MLP Models"
Cohesion: 0.10
Nodes (12): dirichlet_switches(), Model_switchlearning, Modelnn, ThreeNet, kill_features(), paper_switches(), test_global_sampling_with_zero_phi(), test_importance_network_with_zero_phi() (+4 more)

### Community 17 - "Report Generation"
Cohesion: 0.16
Nodes (17): Cell, _agrees(), _fig2(), _fmt(), _leak(), _local_balance(), _mean_of(), _oracle_section() (+9 more)

### Community 18 - "Reproduce CLI and Oracle"
Cohesion: 0.11
Nodes (18): Parallel runs: --jobs N, --threads-per-job, --mnist-jobs (spawn process pool), oracle.json on-demand result file (bound, best_features, g_checkpoint, n_subsets, threads, protocol), select_cells(), main(), make_parser(), positive_gb(), run_base(), run_tune_val() (+10 more)

### Community 19 - "Strict Typing Plan"
Cohesion: 0.13
Nodes (26): Plan Task 5: ruff-clean src/bif, Plan Task 6: cleanup and documentation, Superpowers subagent-driven-development workflow, 2026-10-26-bif-typing.md - typing (mypy strict) implementation plan, Initial mypy --strict error counts per module (297 total), Typing Task 1: mypy config, stubs, hook (green baseline), Typing Task 2: evaluation_metrics, models, local_to_global, Typing Task 3: data package (+18 more)

### Community 20 - "Hyperparameters and Series Status"
Cohesion: 0.10
Nodes (16): Status NIEUDANE (any required seed failed; precedence over other statuses), base_hparams(), build_matrix(), failures(), grid_hparams(), grid_winner(), needs_tuning(), series_status() (+8 more)

### Community 21 - "Paper Reference: Table 1"
Cohesion: 0.14
Nodes (31): sigma, source, value, sigma, source, value, sigma, source (+23 more)

### Community 22 - "Reproduction Results Docs"
Cohesion: 0.12
Nodes (28): bif-paper-results.md - generated reproduction report (Tables 1, 2, 4, Fig. 2), Reproduction environment (Darwin arm64, Apple M5 Pro, torch 2.14.1, 2 threads, seeds 0-4), Table 2 - real data (accuracy on top-k features; sigma from paper Tab. 5), Tab. 2 global upper bound (oracle, informational), Table 4 / Fig. 3 - MNIST 3 vs 8 (post-hoc accuracy), wnioski.md - hand-written conclusions of the BIF reproduction (Polish), Reproduction balance: 22/38 cells at base hyperparameters, 28/38 after tuning, Change report-global-oracle-bound (+20 more)

### Community 23 - "Core Run and Switch Training"
Cohesion: 0.13
Nodes (17): test_pruned global evaluation protocol (non top-k features set to test-set column mean, BatchNorm in train mode), Importance switches S (switch checkpoints and rankings), featimp.loss_function oddities (overwritten args, unused method, unary plus), (a) pe-local KL computed with the global formula, Switch checkpoint name omits point_estimate and kl_term, get_args(), loss_function(), main() (+9 more)

### Community 24 - "INVASE Fair Adult"
Cohesion: 0.10
Nodes (10): aggregate_global_importance(), do_featimp_exp(), FairAdultDataset, get_adult_dataloaders(), Invase, invase_select_data(), main(), Net (+2 more)

### Community 25 - "Reproduce Runner"
Cohesion: 0.14
Nodes (11): Failed-run record in results (value null, failure nonfinite_switches, failure_detail), dirichlet_summary(), _failed_records(), _group_error(), pending(), _record(), run_group(), run_spec() (+3 more)

### Community 26 - "Refactor CLI Design"
Cohesion: 0.16
Nodes (27): 2026-10-24-bif-refactor.md - refactor execution plan (6 tasks), Plan Task 1: move code to src/bif and packaging, Plan Task 2: bif/paths.py and path mapping, Plan Task 3: logging, Plan Task 4: --seed option, 2026-10-24-bif-refactor-design.md - spec: packaging, paths, logging and seed refactor, bif.utils.logger logging design (get_logger), Packaging with uv_build and project.scripts (+19 more)

### Community 27 - "Paper Cell Matrix"
Cohesion: 0.16
Nodes (26): Variant global (switch_nn=0, point_estimate=1, kl_term=0), Variant inst-pe (local point estimate, switch_nn=1, point_estimate=1), Variant inst-samp (local, switch_nn=1, point_estimate=0, kl_term=1), Variant real 'paper-b1' (local, switch_nn=1, point_estimate=1, kl_term=0), Variant real 'params' (local, values from params.yml: sampling + KL), BIF paper (arXiv:2010.13872v2), chapter 5 results, Requirement: real datasets credit, adult_short, intrusion, adult / adult_short dataset (+18 more)

### Community 28 - "Table 1 Synthetic Results"
Cohesion: 0.18
Nodes (24): BIF paper (arXiv:2010.13872v2), section 5, Fig. 2 / Appendix C - global Dirichlet weight distribution (informational), Syn1 (xor), Syn2 (orange_skin), Syn3 (nonlinear_additive), Syn4 (syn4), Syn5 (syn5), Syn6 (syn6) (+16 more)

### Community 29 - "Comparison Methods README"
Cohesion: 0.12
Nodes (26): Comparison-method numbers taken from the paper (L2X, INVASE, SHAP, LIME not run), LIME (comparison method), Next step 2: run L2X, INVASE, SHAP, LIME on the same data and g models, SHAP (comparison method), experiments/comparison_methods (INVASE, L2X, LIME, SHAP with their ranks/), INVASE README - codebase for INVASE instance-wise variable selection, Actor and critic models (any architecture with train and predict), INVASE applications: instance-wise feature selection and prediction with it (+18 more)

### Community 30 - "Reproduce-paper Change"
Cohesion: 0.15
Nodes (25): Design: reproduce-paper-bif-results, bif-mnist: do_featimp_exp / local_switch_eval return the accuracy list (logging unchanged), nonlinear_additive dataset .npy overwritten on every run (race under --jobs), results.jsonl record format (cell_id, variant, k, seed, value, hparams, hp_source, threads, env, git_commit), Proposal: reproduce-paper-bif-results, xor --seed 0 MCC about 0.35 vs paper Syn1 MCC 1.0, Spec delta paper-experiments (reproduce-paper-bif-results), Credit from OpenML 1597 (parquet -> data/Kaggle_Credit/creditcard.csv, Class as int) (+17 more)

### Community 31 - "Memory-budget Scheduler Design"
Cohesion: 0.12
Nodes (21): Open question: merge very short xor groups to cut fresh-process overhead, runner.execute (process pools and scheduling), Change reproduce-paper-bif-results (creates the paper-reproduction capability), Fresh process per group (own executor with one process), Per-record group duration and peak RSS, Heaviest-first (LPT) group order, Memory-budget scheduler in bif-reproduce (--mem-budget, default 70% of RAM), Modified capability paper-reproduction: Budżet pamięci, Kolejność od najcięższych grup, Pomiar czasu i pamięci grupy (+13 more)

### Community 32 - "Tune-val Change Design"
Cohesion: 0.15
Nodes (21): Authors' 2020 grids from git history (df5400d sampling_nokl, 1cd3d71 point_nokl), Current state: Tab. 1 base hyperparameters, --tune on test, data split, evaluation, Open question: ask the authors for the configuration files used in Tab. 1?, Finding: authors ran the variants separately, both without KL (sampling_nokl, point_nokl, 2020), Finding: params.yml has one configuration per dataset (created 2023-03-10, after the paper), Finding: pe with the authors' settings approaches the paper, Compute: about 1000 short validation runs plus 60 final runs (about an hour on M5 Pro), Tune local variants on validation (new hyperparameter source val, --tune-val) (+13 more)

### Community 33 - "Tune-val Tests"
Cohesion: 0.14
Nodes (10): fake_value(), FakeExecute, log(), namespace(), rec(), test_main_tune_val_then_report(), test_only_local_table1_cells_have_a_val_grid(), test_tune_val_stages() (+2 more)

### Community 34 - "Compliance Criterion"
Cohesion: 0.21
Nodes (14): load_reference(), mnist_ref(), _paper_value(), PaperValue, status(), table1_ref(), table2_ref(), tolerance() (+6 more)

### Community 35 - "Validation Grid and Winner"
Cohesion: 0.15
Nodes (15): _best_config(), _latest(), leak_values(), newest_records(), val_grid_hparams(), val_winner(), without_split(), grid_records() (+7 more)

### Community 36 - "Runner Tests"
Cohesion: 0.21
Nodes (16): execute(), group_runs(), crash_once_group(), fast_spec(), test_dead_worker_groups_are_retried(), test_dirichlet_summary_for_global(), test_legacy_record_without_measurement_counts_as_done(), test_local_table1_records_carry_the_label_leak() (+8 more)

### Community 37 - "Code Quality Specs"
Cohesion: 0.11
Nodes (18): Capability: code-quality, Cleanup: featimp_test.py and requirements.txt removed, feature_hyperparam.py moved to experiments/ and fixed, Requirement: Lint and formatting (ruff check and format, experiments/ excluded), Requirement: Pre-commit hooks (ruff check --fix, ruff format, mypy via uv run), Task 1.3: ruff and mypy in pre-commit, legacy files removed (f85c44b), Task 4.1: ruff clean in src/bif (c222ca0), Task 4.4: feature_hyperparam.py moved to experiments/, bif.run call fixed (76c5095), Typing stubs and ignore_missing_imports policy (pandas-stubs, types-pyyaml; sklearn.* and torchvision.* only) (+10 more)

### Community 38 - "Results Store and Tuning"
Cohesion: 0.14
Nodes (12): g_checkpoint record field and stale-record filter (store.is_current, LEGACY map), run_tune(), append_records(), done_keys(), is_current(), read_records(), record_dataset(), run_key() (+4 more)

### Community 39 - "Paper-experiments Spec (PL)"
Cohesion: 0.12
Nodes (23): Requirement: Testy serii przebiegów (seed suffix and --runs_num tests), Requirement: Konsola i plik logu (console INFO, outputs/logs/bif.log DEBUG), Requirement: Logowanie zamiast print (no print in the package), Requirement: Poziomy komunikatów (INFO / DEBUG / WARNING), bif command (main BIF run on tabular data), bif-train command (train/test model g), outputs/ directory (checkpoints_bif, rankings, results, logs), Requirement: Niezależność od katalogu roboczego (cwd independence) (+15 more)

### Community 40 - "MNIST Point/Sample Estimators"
Cohesion: 0.11
Nodes (8): LogReg, loss_function(), MnistGlobalPatches, MnistNet, Net, point_est(), sample_est(), SwitchWrapper

### Community 41 - "Memory Estimation"
Cohesion: 0.13
Nodes (11): Step: memory budget and freezing g (75 -> 28.8 min), default_budget_gb(), estimate_gb(), group_cost(), order_groups(), peak_rss_mb(), physical_ram_gb(), run_cost() (+3 more)

### Community 42 - "INVASE PyTorch Port"
Cohesion: 0.11
Nodes (3): Invase, Net, main()

### Community 43 - "pe vs samp Conclusions"
Cohesion: 0.15
Nodes (14): Leak / leak_truth metric (label leakage in selected features), Local-cell balance: 5/12 base, 6/12 best (optimistic), 3/12 validation-tuned, Local inst-samp variant (Dirichlet sampling), Real-data local variant from params.yml (sampling + KL), 3.7 table: pe base vs validation-tuned, leak and sampling without KL, Next step 4: leak as an additional metric for comparing local methods, Thesis C: sampling and point estimate give similar results, Refactor out of scope (typing, experiments refactor, fixes, algorithm changes) (+6 more)

### Community 44 - "Process Pool Execution"
Cohesion: 0.13
Nodes (8): _collect(), _Group, GroupResult, _next_group(), _run_pool(), _run_sequential(), _Series, worker()

### Community 45 - "Test Reference and Run API"
Cohesion: 0.19
Nodes (6): cpu_name(), env_fingerprint(), check_reference(), lookup(), record(), test_reference_lookup_unknown_machine()

### Community 46 - "Reproducibility Spec"
Cohesion: 0.15
Nodes (13): Reference result: xor, seed 0, MCC 0.3476388888888889 (commit 6b2dbb1), Capability: reproducibility, Requirement: Computation invariance (reference MCC 0.3476388888888889), Requirement: bif-mnist keeps the default --seed 5, Requirement: --seed option (seeds random, numpy, torch; seed or its absence logged), Task 3.2: --seed option (3b0ee18, 2ce9fef), Requirement: Series tests (seed in checkpoint name and CSV row, --runs_num 2 --seed 0), Requirement: Run series (--runs_num N with seeds s..s+N-1) (+5 more)

### Community 47 - "Evaluation Metrics"
Cohesion: 0.19
Nodes (10): evaluation_metrics latent bugs (binary_classification_metrics, create_rank, compute_median_rank), (c) ties and NaN in the create_rank ranking, binary_classification_metrics(), compute_median_rank(), create_rank(), get_mmc(), get_tpr(), onehot() (+2 more)

### Community 48 - "Report Tests"
Cohesion: 0.27
Nodes (17): render(), oracle_entry(), rec(), records(), test_fig2_uses_newest_record_per_seed(), test_leak_of_successful_seeds_with_the_fields(), test_oracle_section_flags_unreachable_paper_value(), test_oracle_section_without_usable_bound() (+9 more)

### Community 50 - "Paper-reproduction Spec Deltas"
Cohesion: 0.14
Nodes (19): optimize-reproduce-runtime: design.md, optimize-reproduce-runtime: proposal.md, optimize-reproduce-runtime: spec delta for paper-reproduction, optimize-reproduce-runtime: tasks.md, variant-configs-table1: design.md, variant-configs-table1: proposal.md, Modified capability paper-reproduction: Strojenie wariantów lokalnych na walidacji, Sampling bez KL, Wskaźnik wycieku etykiety, variant-configs-table1: spec delta for paper-reproduction (+11 more)

### Community 51 - "FC Network and Typing Bugs"
Cohesion: 0.12
Nodes (10): nn_3hidden.FC_net: unsupported which_norm leaves self.which_norm unset, featimp __main__ returns only [accuracy] or None (dead len(vals)==3 branch), featimp.test_pruned_syn: mcc undefined for non-synthetic datasets, Loose types and minor findings (point_estimate int, Any, unused args, BatchNorm None), switch_mnist_featimp --big-classifier/--big-selector always true, switch_MLP undefined-variable paths (Modelnn, ThreeNet, Model_switchlearning), SwitchWrapper.forward uses unset self.classifier (class unused), mnist_utils.test_classifier_epoch logs only the last batch loss (+2 more)

### Community 52 - "Packaging and CLI Specs"
Cohesion: 0.16
Nodes (13): Command: bif-mnist (BIF on MNIST), Command: bif-mnist-posthoc (train the post hoc evaluation classifier on MNIST), Command: bif-train (train or test the g model), Requirement: Console commands (bif, bif-train, bif-mnist, bif-mnist-posthoc), Requirement: MNIST experiment (digits 3 vs 8, patch selection, accuracies for k = 1..5), Task 2.1: move code to src/bif, console commands, absolute imports (aa80991), Failure: CUDA-saved MNIST classifier fails torch.load on a machine without GPU, Requirement: Compatibility regression tests (syn4 and syn6 local runs, ragged array, bif-mnist on CPU) (+5 more)

### Community 53 - "Known Code-vs-paper Problems"
Cohesion: 0.19
Nodes (15): Paper Appendix B.1: point estimate without KL regularizer, Local inst-pe variant (point estimate, no KL), Real-data local variant per Appendix B.1 (point estimate, no KL), Missing hyperparameters: params.yml has one variant per dataset, Cell status (ZGODNE, LEPSZE, ROZNICA, BRAK, NIEUDANE), Variant hyperparameter fallback (inst-pe always without KL), (b) KL annealing computed from the epoch number, Change fix-inst-pe-kl-and-nan-guard (+7 more)

### Community 54 - "Orange-skin Checkpoint Fix"
Cohesion: 0.17
Nodes (14): Model g (pretrained classifier explained by BIF, loaded from a checkpoint into FC), Design: fix-orange-skin-checkpoint, Checkpoint-vs-data compatibility test (test accuracy within 0.05 of acc_X.XX in file name), Fig. 2 section uses the newest current dirichlet record per seed, bif.checkpoints module: G_CHECKPOINTS map, LEGACY_G_CHECKPOINTS, g_checkpoint_path, Proposal: fix-orange-skin-checkpoint, Claim: Syn3 has larger Dirichlet uncertainty than Syn2 (sum of sigma), os.listdir checkpoint selection depends on filesystem order (featimp.main, train_network.test) (+6 more)

### Community 55 - "L2X MNIST Explain"
Cohesion: 0.18
Nodes (6): L2X(), load_mnist_data(), main(), test_model(), train_model(), main()

### Community 56 - "Checkpoint Resolution"
Cohesion: 0.21
Nodes (6): g_checkpoint_path(), resolve_g_checkpoint(), _get_columns(), load_dataset(), _load_file(), _load_json()

### Community 57 - "inst-pe KL and NaN Fix"
Cohesion: 0.18
Nodes (14): Local switch checkpoint name collision (inst-samp / inst-pe share one file), REFACTOR_PROBLEMS.md (log of paper-code problems found, not fixed), bif-reproduce command (runs the paper BIF cell matrix, 5 seeds, resumable), Design: fix-inst-pe-kl-and-nan-guard, Active change optimize-reproduce-runtime (also edits runner.py), Grid winner selection: config failed on tuning seed scores -inf; all failed gives None, Proposal: fix-inst-pe-kl-and-nan-guard, NaN artifact: inst-pe with KL gives spurious MCC (-0.571 Syn3, -0.180 Syn4, 0.610 Syn5) (+6 more)

### Community 58 - "Cells and Recompute Tests"
Cohesion: 0.17
Nodes (3): by_k(), saved_base_run(), test_recomputed_run_equals_saved()

### Community 59 - "Regression References"
Cohesion: 0.19
Nodes (9): Next step 1: seed numpy after loading data, ast_check.py AST equivalence check (.superpowers/sdd), VERIFY block (mypy, ruff, pytest, AST check, import check), Regression reference: xor with seed 0 gives mcc 0.3476388888888889 (commit 6b2dbb1), Run-to-run variation comes from torch (numpy seeded inside generators), Typing verification after each step (5 checks), tests/ directory (pytest incl. smoke test), Per-machine reference values (tests/reference_values.json, BIF_RECORD_REFERENCE) (+1 more)

### Community 60 - "Seeded Multi-run Plan"
Cohesion: 0.30
Nodes (13): 2026-10-26-bif-runs.md - runs_num / seed-in-outputs implementation plan, Plan Task 1: seed in file names and CSV row, Plan Task 2: --runs_num loop with summary, Plan Task 3: run the series and report, 2026-10-26-bif-runs-design.md - spec: --runs_num, seed in outputs, experiment series, Seed as the last column of the results CSV, run_once(args) -> float | None (former body of main), --runs_num loop in bif.run (seeds s..s+N-1, summary line) (+5 more)

### Community 61 - "L2X MNIST Patch Experiment"
Cohesion: 0.22
Nodes (8): do_featimp_exp(), l2x_select_data(), L2XModel, main(), parse_args(), test_classifier_epoch(), train_classifier(), train_model()

### Community 62 - "Packaging Modernization Change"
Cohesion: 0.20
Nodes (14): Baseline: paper fork master (7824b50), Paper: Bayesian Importance of Features (BIF), Adamczewski, Harder, Park, arXiv:2010.13872, Capability: paper-experiments, Change: modernize-packaging-logging, experiments/ directory (comparison methods and trade-off scripts), Requirement: Comparison methods and trade-offs (L2X, INVASE, LIME, SHAP; Tables 1 and 3, Figs. 3 and 4), Requirement: Pretrained and custom g models (--train_model 1, bif-train --mode train), Requirement: Global and local explanations (--switch_nn 0 or 1, Dirichlet over feature importance) (+6 more)

### Community 63 - "Oracle Upper Bound"
Cohesion: 0.21
Nodes (6): evaluate_subset(), load_model_g(), load_test_data(), oracle_bound(), test_bound_is_the_best_single_feature(), test_evaluate_subset_equals_test_pruned()

### Community 65 - "Synthetic Data Generation"
Cohesion: 0.33
Nodes (9): create_data(), generate_additive_labels(), generate_data(), generate_data_forinvasecode(), generate_ground_truth(), generate_invase(), generate_orange_labels(), generate_subtract_labels() (+1 more)

### Community 67 - "numpy/torch Compat Change"
Cohesion: 0.17
Nodes (10): Capability: packaging-and-cli, Requirement: Independence from working directory (no sys.path edits, no machine-specific absolute paths), Requirement: Repository layout (src/bif, data/, outputs/, experiments/; outputs and downloaded data git-ignored), Requirement: Installation via uv (Python >= 3.12, uv sync, deps only in pyproject and uv.lock), Task 1.1: Python 3.12, uv, pyproject.toml and uv.lock (af5bc87), Task 2.2: bif.paths replaces all paths, .gitignore (85f6e1e), Task 4.3: pyproject and .gitignore tidy-up, stray sys.path (e88eb3f), Change: modern-numpy-torch-compat (+2 more)

### Community 68 - "Report Val Row Requirements"
Cohesion: 0.24
Nodes (12): Slide on pe vs samp in presentations/2026-11-23-reprodukcja-bif/, docs/reproduction/wnioski.md (pe vs samp section), Documentation: README, wnioski.md, REFACTOR_PROBLEMS.md, slide, Report: val row in Tab. 1 and separate balance line, Requirement: Wyniki strojenia na walidacji w raporcie (val rows in the report), Task 5.1: report.py val row, leak column and balance line, Task 6.3: generate the report and write the pe vs samp section in wnioski.md, Task 6.5: update the pe vs samp slide of the 2026-11-23 presentation and rebuild the PDF with tectonic (+4 more)

### Community 69 - "Logging Spec"
Cohesion: 0.18
Nodes (8): Capability: logging, Requirement: Console INFO and bif.log DEBUG (appended, handlers configured once), Requirement: Message levels (results INFO, tensor dumps DEBUG, numeric anomalies WARNING), Requirement: Logging instead of print (bif.* loggers, also for scripts), Requirement: Import without side effects (no computation, no output directories), Task 1.2: remove import-time logic, dicts instead of dataset if-ladders (6b2dbb1), Task 3.1: replace print with logger (9acd1e0), Task 3.3: lazy logger configuration, single outputs/logs/bif.log (45a2838, 79c8362)

### Community 70 - "Strict Typing Change"
Cohesion: 0.27
Nodes (8): Known bug: get_data stray apostrophe always regenerates synthetic data, REFACTOR_PROBLEMS.md registry of known paper-code problems, Task 4.2: README and REFACTOR_PROBLEMS.md (09625e2), Change: enforce-strict-typing, Task 1.1: design document and plan (ab368a9, d277fcd), Task 3.1: README developer workflow and REFACTOR_PROBLEMS.md (2917b97), Known bug: alternating branch in the metrics (left unfixed), Task 2.2: entries in REFACTOR_PROBLEMS.md

### Community 71 - "Memory Calibration Tasks"
Cohesion: 0.30
Nodes (9): Peak memory measurement per (dataset, variant) cell (task 1.2), Re-measurement after torch.no_grad() in test (task 4.5), Re-measurement after S-only test (task 4.7), g-network rows per step: batch·S in training, n_test·S in test, Task 1.2: measure peak RSS per (dataset, variant) and MNIST at --jobs 2, Task 2.1: estimate_gb(group) with BASE/K_TRAIN/K_TEST and 20% headroom, Task 4.5: re-measure sampling cells after no_grad and recalibrate K_TEST/K_TRAIN, Task 4.7: re-measure after S-only test and recalibrate K_TEST (+1 more)

### Community 72 - "Seeded Multi-run Specs"
Cohesion: 0.18
Nodes (9): Requirement: Smoke test (bif --dataset xor --seed 0 from a temp dir, reference MCC), Command: bif (main BIF run on tabular data), Requirement: Hyperparameters from file (params.yml per dataset, --load_params), Metric: classification accuracy on the k most important features (--ktop_real), Requirement: Real datasets (credit, adult_short, intrusion; accuracy on top-k features), Task 4.5: smoke test xor with --seed 0, pytest in dev group (aebfa94), Baseline (aebfa94): mypy src/bif 6 errors, mypy --strict 297 errors, Change: seeded-multi-run (+1 more)

### Community 73 - "Smoke Tests"
Cohesion: 0.40
Nodes (5): test_bif_mnist_runs_on_cpu(), test_runs_num_loops_over_seeds(), test_seed_in_checkpoint_name_and_csv(), test_syn_local_switches_run(), test_xor_seed0_mcc()

### Community 74 - "Validation Split Tests"
Cohesion: 0.20
Nodes (5): no_save(), rows(), test_no_split_is_the_paper_split(), test_unknown_split_and_real_data_are_rejected(), test_validation_part_comes_from_the_training_part()

### Community 75 - "INVASE MNIST Experiment"
Cohesion: 0.31
Nodes (8): do_featimp_exp(), invase_select_data(), main(), parse_args(), test_classifier_epoch(), train_classifier(), train_model(), Table 3 benchmark: MNIST data

### Community 76 - "Pre-commit Config"
Cohesion: 0.20
Nodes (9): entry, id, language, name, pass_filenames, types, repos, hooks (+1 more)

### Community 77 - "Label Leakage Design"
Cohesion: 0.42
Nodes (7): runner.run_spec (runs one run specification), Label leakage: importance network encodes the label in the mask S, Label-leakage indicator leak / leak_truth in records and report, Requirement: Wskaźnik wycieku etykiety (label-leakage indicator), Task 4.1: leak and leak_truth module in bif/reproduce, Task 4.2: run_spec uses compute_switches and evaluate and writes leak fields, Task 6.1: recompute base local cells Syn1-6 with --force to add leak fields

### Community 78 - "bif-mnist Spec Requirements"
Cohesion: 0.33
Nodes (9): Requirement: Testy regresji zgodności (syn4, syn6, array build, MNIST CPU), bif-mnist command (BIF on MNIST), bif-mnist-posthoc command (post hoc evaluation classifier on MNIST), Requirement: Instalacja przez uv (Python >= 3.12, uv sync, uv.lock), Requirement: Komendy konsolowe (bif, bif-train, bif-mnist, bif-mnist-posthoc), Requirement: Działanie bez GPU (CPU-only bif and bif-mnist), Requirement: MNIST (digits 3 vs 8, patch selection, k = 1..5), Requirement: Współczesny stos numeryczny (numpy 2.x, torch 2.x, syn4-6 local) (+1 more)

### Community 79 - "Hyperparams: orange_skin"
Cohesion: 0.22
Nodes (8): orange_skin, alpha, batch, epochs, kl_term, lr, point_estimate, switch_nn

### Community 80 - "Hyperparams: adult_short"
Cohesion: 0.22
Nodes (9): adult_short, alpha, batch, epochs, kl_term, lr, num_Dir_samples, point_estimate (+1 more)

### Community 81 - "Hyperparams: credit"
Cohesion: 0.22
Nodes (9): credit, alpha, batch, epochs, kl_term, lr, num_Dir_samples, point_estimate (+1 more)

### Community 82 - "Hyperparams: intrusion"
Cohesion: 0.22
Nodes (9): intrusion, alpha, batch, epochs, kl_term, lr, num_Dir_samples, point_estimate (+1 more)

### Community 83 - "Hyperparams: nonlinear_additive"
Cohesion: 0.22
Nodes (9): nonlinear_additive, alpha, batch, epochs, kl_term, lr, num_Dir_samples, point_estimate (+1 more)

### Community 84 - "Hyperparams: subtract"
Cohesion: 0.22
Nodes (9): subtract, alpha, batch, epochs, kl_term, lr, num_Dir_samples, point_estimate (+1 more)

### Community 85 - "Hyperparams: syn4"
Cohesion: 0.22
Nodes (9): syn4, alpha, batch, epochs, kl_term, lr, num_Dir_samples, point_estimate (+1 more)

### Community 86 - "Hyperparams: syn5"
Cohesion: 0.22
Nodes (9): syn5, alpha, batch, epochs, kl_term, lr, num_Dir_samples, point_estimate (+1 more)

### Community 87 - "Hyperparams: syn6"
Cohesion: 0.22
Nodes (9): syn6, alpha, batch, epochs, kl_term, lr, num_Dir_samples, point_estimate (+1 more)

### Community 88 - "Hyperparams: xor"
Cohesion: 0.22
Nodes (9): xor, alpha, batch, epochs, kl_term, lr, num_Dir_samples, point_estimate (+1 more)

### Community 89 - "Quality Gates Requirements"
Cohesion: 0.52
Nodes (7): Task 5.2: quality gates (ruff, mypy, pytest, pre-commit), Task 7.1: quality gates and BIF_SLOW recompute test, Requirement: Hooki pre-commit (ruff check --fix, ruff format, mypy), Requirement: Lint i formatowanie (ruff check and ruff format), Requirement: Pakiet otypowany (py.typed marker), Requirement: Ścisłe sprawdzanie typów (mypy strict), Requirement: Metody porównawcze i trade-offy (L2X, INVASE, LIME, SHAP in experiments/)

### Community 90 - "Sampling Without KL Guard"
Cohesion: 0.57
Nodes (6): Finding: samp without KL crashes on current torch (Gamma argument validation at φ = 0), Sampling without KL no longer aborts the run, Requirement: Sampling bez KL (sampling without KL), Task 1.2: test that a NaN-switch run is recorded as failed and the series continues, Requirement: Nieskończone przełączniki (non-finite switches error), Requirement: Zapis i wznawianie (JSONL results, resume, failed records)

### Community 91 - "OpenSpec Config"
Cohesion: 0.33
Nodes (5): context, rules, design, proposal, schema

## Ambiguous Edges - Review These
- `Requirement: Real datasets (credit, adult_short, intrusion; accuracy on top-k features)` → `Git-ignore manually downloaded credit and covtype data`  [AMBIGUOUS]
  openspec/changes/archive/2026-10-27-modern-numpy-torch-compat/proposal.md · relation: references
- `Decision 4: φ → 0 guard: Gamma without argument validation and zero masking` → `Requirement: Poziomy komunikatów (INFO / DEBUG / WARNING)`  [AMBIGUOUS]
  openspec/changes/variant-configs-table1/design.md · relation: conceptually_related_to
- `Requirement: Smoke test (bif --dataset xor --seed 0 from a temp directory)` → `Requirement: Niezmienność obliczeń (computation invariance, per-machine xor reference)`  [AMBIGUOUS]
  openspec/specs/code-quality/spec.md · relation: conceptually_related_to
- `--tune-val validation-split tuning of the 12 local Table 1 cells` → `3.7 Point estimate and sampling with their own configurations (change variant-configs-table1)`  [AMBIGUOUS]
  docs/reproduction/wnioski.md · relation: conceptually_related_to
- `Table 3 benchmark: MNIST data` → `Table 4 / Fig. 3 - MNIST 3 vs 8 (post-hoc accuracy)`  [AMBIGUOUS]
  README.md · relation: conceptually_related_to
- `Dirichlet prior (alpha0) and approximate posterior (alpha)` → `Algorithm 1: Global BIF`  [AMBIGUOUS]
  docs-paper/2010.13872v2.pdf · relation: references

## Knowledge Gaps
- **69 isolated node(s):** `bif`, `Baseline: paper fork master (7824b50)`, `Task 1.1: Python 3.12, uv, pyproject.toml and uv.lock (af5bc87)`, `Task 2.1: move code to src/bif, console commands, absolute imports (aa80991)`, `Task 2.2: bif.paths replaces all paths, .gitignore (85f6e1e)` (+64 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 544 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **10 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Paper reference values (paper_reference.yml; sigma null when the paper has none)` connect `Paper Cell Matrix` to `Paper Reference: MNIST`, `Reproduce-paper Change`?**
  _High betweenness centrality (0.072) - this node is a cross-community bridge._
- **Are the 29 inferred relationships involving `Cell` (e.g. with `run_base()` and `run_tune()`) actually correct?**
  _`Cell` has 29 INFERRED edges - model-reasoned connections that need verification._
- **What connects `bif`, `Baseline: paper fork master (7824b50)`, `Task 1.1: Python 3.12, uv, pyproject.toml and uv.lock (af5bc87)` to the rest of the system?**
  _69 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `BIF Paper Concepts` be split into smaller, more focused modules?**
  _Cohesion score 0.07042253521126761 - nodes in this community are weakly interconnected._
- **Why does `Global upper bound (oracle) for Tab. 2: best accuracy over all k-feature subsets (bif-reproduce --oracle)` connect `Paper Cell Matrix` to `Reproduce CLI and Oracle`, `Oracle Upper Bound`, `Reproduce-paper Change`, `Core Run and Switch Training`?**
  _High betweenness centrality (0.037) - this node is a cross-community bridge._

### Low-confidence Hints
_AMBIGUOUS edges — the extractor was unsure. Verify before acting on these._

- **What is the exact relationship between `Requirement: Real datasets (credit, adult_short, intrusion; accuracy on top-k features)` and `Git-ignore manually downloaded credit and covtype data`?**
  _Edge tagged AMBIGUOUS (relation: references) - confidence is low._
- **What is the exact relationship between `Decision 4: φ → 0 guard: Gamma without argument validation and zero masking` and `Requirement: Poziomy komunikatów (INFO / DEBUG / WARNING)`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._