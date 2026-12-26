# V2.1 problems and their solutions

Protocol: reproduce, isolate, verify, correct one thing, test it, document it. Each fix has a test that failed before.

| ID | Symptom | Cause | Solution | Evidence |
|---|---|---|---|---|
| P01 | Non-finite gradients of the state model on long gaps | `torch.matrix_exp` backward overflows for large rate x time | Own kernel by uniformization, with gradients (V21-D5) | `test_v21_kernels` |
| P02 | Speed, feed and depth unknown for all ten tools | The release records none; one parameter set was used | Measured load and duration as a registered arm; path and flags kept (V21-D3) | `test_v21_data`, arm `d_regime` |
| P03 | Untrained forecast 5,800 s off on a monitor tool | Ridge predictions clipped at 1 s give errors near 7 in log units; the fitted spread of 1.2 to 1.7 makes the lognormal mean three times its median | Errors in seconds given a positive life; registered comparison before adoption (V21-D13) | V21-B0 |
| P04 | Arms with ridge and age starts could have shared stored stages | The kind of anchor was missing in the names of stored results | Added; a mismatch raises | `test_v21_course.Resuming` |
| P05 | `1 - S(0)` slightly negative | Rounding | Clamped in the absolute-time distribution | `test_v21_course.Prospective` |
| P06 | A refit crashed when a stage's median epoch was zero | P9b looked for the first row of an empty history | First row that has the number, else none | `test_v21_runs.Sharing` |
| P07 | Arm `a_no_diversity` crashed on loading P3 | A stored P3 result also overwrote the untrained attention of the loading arm with that of the storing arm | Parts not yet trained at a stage are never loaded from it | `test_v21_runs.Sharing` |
| P08 | The runner did not start outside the tests | Vendor code imported before its path was set | Every module sets the path first | `test_v21_runs.Standalone` |
| P09 | A class of tests needed minutes, one failed | A new stage was missing in the tests' "one epoch" table and trained 40 epochs | Added | `test_v21_runs.Sharing` |
| P10 | Every state model started with all probability in the last state, and could not leave it | The fitted lifetime counts in 100 s and was passed on as seconds: 33.6 instead of 3,362 s, rates 100 times too fast. Rates move by about 0.001 per update, so training could not repair it. Found by a test that asked whether the force recording moves the speed posterior | Unit corrected, and the exit rule of P5b is now enforced: the stage fails if one state holds more than 98% of the fit tools' passes (V21-D19). The pilot was stopped in P3; nothing trained before this fix is used | `test_v21_course.States` |
| P11 | After a restart, or in an arm that shares P8a, the surprise in the revision loss was zero | The stored usefulness snapshot held the network but not the sizes of change fitted with it | The whole snapshot is stored | `test_v21_course.Resuming.test_usefulness_snapshot_survives_a_restart` |
| P12 | Arms `t_single`, `p_absolute`, `p_absolute_moments` and `f1110` crashed on continuing from a shared P8a | The snapshot also loaded parts that are trained later and have another shape there | Only parts learned up to P8a are loaded. Found by running all 116 arms once on synthetic tools | same test |
| P13 | A second recording of the same pass could not be replayed (V21-N2) | WP02's force replay accepts one recording per pass | The second one is compared with the same references and never becomes one; ordinary replays are unchanged | `test_v21_streams.SecondRecording` |
